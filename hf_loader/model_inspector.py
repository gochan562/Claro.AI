from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import json
import logging

log = logging.getLogger(__name__)


@dataclass
class ModelContext:
    """Everything the loader needs to know about a repo, with zero task knowledge."""

    model_id: str
    config: Any = None
    is_diffusers: bool = False
    auto_map: dict = field(default_factory=dict)
    architectures: list = field(default_factory=list)
    model_type: Optional[str] = None
    is_encoder_decoder: bool = False
    has_image_processor: bool = False
    has_feature_extractor: bool = False
    has_tokenizer: bool = True

    # Convenience views ----------------------------------------------------
    @property
    def trust_remote_code(self) -> bool:
        # Custom code repos always need it; otherwise let the strategy decide.
        return bool(self.auto_map) or self.model_type in _REMOTE_MODEL_TYPES

    @property
    def primary_architecture(self) -> Optional[str]:
        return self.architectures[0] if self.architectures else None


# A *tiny* allowlist of model_types known to ship remote code (e.g. early MSA, mPLUG, etc.).
# This is NOT an architecture→loader map; it only flags trust_remote_code.
_REMOTE_MODEL_TYPES = set()  # populated lazily, see below


class _RawConfigMetadata:
    """Read-only attribute view over raw config.json metadata."""

    def __init__(self, data: dict):
        for key, value in data.items():
            if isinstance(key, str):
                try:
                    setattr(self, key, value)
                except Exception:
                    pass


def _repo_files(model_id: str) -> set[str]:
    try:
        local = Path(model_id)
        if local.is_dir():
            return {str(p.relative_to(local)) for p in local.rglob("*") if p.is_file()}
    except Exception as e:
        log.debug("Could not list local repo files for %s: %s", model_id, e)
    try:
        from huggingface_hub import HfApi
        return set(HfApi().list_repo_files(model_id))
    except Exception as e:  # offline / private / not found
        log.debug("Could not list repo files for %s: %s", model_id, e)
        return set()


def _read_raw_config(model_id: str) -> dict:
    """Read config.json as plain JSON metadata. Never executes repo code."""
    try:
        local = Path(model_id) / "config.json"
        if local.is_file():
            with local.open("r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception as e:
        log.debug("Could not read local config.json for %s: %s", model_id, e)
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(model_id, "config.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        log.debug("Could not read raw config.json for %s: %s", model_id, e)
        return {}


def inspect(model_id: str, **config_kwargs) -> ModelContext:
    """
    Inspect a HF repo in priority order without executing repository code:
        1. Diffusers (model_index.json present)            -> short-circuit
        2. raw config.json metadata                        -> custom auto_map
        3. built-in AutoConfig(trust_remote_code=False)    -> trusted classes
        4. raw config.json metadata fallback               -> custom architecture

    For repos declaring custom code (auto_map), raw config.json metadata is
    authoritative; Transformers is not asked to instantiate remote config code.
    """
    try:
        from transformers import AutoConfig
    except ImportError as exc:
        raise RuntimeError(
            "Transformers is required only when inspecting a model on the server. "
            "Notebook cell generation does not require it."
        ) from exc

    files = _repo_files(model_id)
    if "model_index.json" in files:
        return ModelContext(model_id=model_id, is_diffusers=True, has_tokenizer=False)

    raw = _read_raw_config(model_id)
    raw_auto_map = raw.get("auto_map") if isinstance(raw.get("auto_map"), dict) else {}

    config = None
    config_error = None
    if not raw_auto_map:
        # No custom config class declared: use trusted built-in config classes
        # only. Never retry with trust_remote_code=True.
        try:
            config = AutoConfig.from_pretrained(
                model_id, trust_remote_code=False, **config_kwargs
            )
        except Exception as exc:
            config_error = exc

    def field(name, default=None):
        if config is not None and hasattr(config, name):
            value = getattr(config, name)
            if value is not None:
                return value
        if name in raw:
            return raw.get(name, default)
        return default

    auto_map = field("auto_map", {}) or {}
    if not isinstance(auto_map, dict):
        auto_map = {}
    architectures = list(field("architectures", []) or [])
    model_type = field("model_type", None)
    model_type = str(model_type).lower() if model_type else None
    is_encoder_decoder = bool(field("is_encoder_decoder", False))

    if config is None and raw_auto_map:
        # Custom-code repo: raw config.json metadata is enough to resolve the
        # loader. Fail gracefully if the metadata does not identify anything.
        if not (auto_map or architectures or model_type):
            raise RuntimeError(
                f"Could not inspect custom model configuration for {model_id} "
                "safely (raw config.json has no usable architecture metadata)."
            )
        config_obj = _RawConfigMetadata(raw)
    elif config is not None:
        config_obj = config
    elif raw and (auto_map or architectures or model_type):
        config_obj = _RawConfigMetadata(raw)
    else:
        detail = (
            f"{type(config_error).__name__}: {config_error}"
            if config_error is not None
            else "config.json unavailable"
        )
        raise RuntimeError(
            f"Could not inspect model configuration for {model_id} with trusted "
            f"built-in config classes; remote code was not executed ({detail})."
        ) from config_error

    metadata = " ".join(
        str(getattr(config_obj, name, "") or "")
        for name in ("processor_class", "image_processor_type", "feature_extractor_type")
    ).lower()
    names = " ".join(str(a) for a in architectures).lower() + " " + str(model_type or "").lower()
    haystack = metadata + " " + names
    has_image_processor = (
        any(marker in haystack for marker in ("vision", "image", "ocr", "document", "llava", "pix2struct"))
        or "preprocessor_config.json" in files
    )
    has_feature_extractor = any(
        marker in haystack for marker in ("audio", "speech", "whisper")
    )

    return ModelContext(
        model_id=model_id,
        config=config_obj,
        is_diffusers=False,
        auto_map=auto_map,
        architectures=architectures,
        model_type=model_type,
        is_encoder_decoder=is_encoder_decoder,
        has_image_processor=has_image_processor,
        has_feature_extractor=has_feature_extractor,
    )
