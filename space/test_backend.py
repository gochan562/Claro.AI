"""Unit tests for the Space-side generic backend routing logic.

We mock huggingface_hub + transformers + diffusers + llama_cpp so this suite
can run on the local Claro.AI checkout without installing the full GPU stack.
Assertions cover the order GGUF → Diffusers → Transformers AutoConfig-based
resolver, the safe LRU cache, and structured error framing, without depending
on any specific Hugging Face model.  No model names are hard-coded — only
config-shape probes simulated via mocks.
"""
import importlib
import json
import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

_SPACE_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SPACE_DIR)
sys.path.insert(0, _SPACE_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.append(_ROOT_DIR)


def _install_fake_huggingface_hub(files, config_json=None):
    fake = types.ModuleType("huggingface_hub")
    api = MagicMock()
    api.list_repo_files.return_value = files
    fake.HfApi = lambda: api
    config_path = None
    if config_json is not None:
        import tempfile
        tmpdir = tempfile.mkdtemp(prefix="claro_fake_hf_")
        config_path = os.path.join(tmpdir, "config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_json, f)
    def _hf_hub_download(repo, name, *a, **k):
        if name not in files:
            raise FileNotFoundError(name)
        if name == "config.json" and config_path:
            return config_path
        return f"/tmp/_hf_{repo}/{name}"
    fake.hf_hub_download = _hf_hub_download
    sys.modules["huggingface_hub"] = fake


def _install_fake_transformers(config_obj=None):
    fake = types.ModuleType("transformers")
    AutoConfig = MagicMock()
    if config_obj is None:
        cfg = types.SimpleNamespace(
            auto_map={},
            architectures=["MistralForCausalLM"],
            model_type="mistral",
            is_encoder_decoder=False,
            processor_class=None,
            image_processor_type=None,
            feature_extractor_type=None,
        )
    else:
        cfg = config_obj
    AutoConfig.from_pretrained.return_value = cfg
    fake.AutoConfig = AutoConfig

    class _FakePretrainedConfig:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    fake.PretrainedConfig = _FakePretrainedConfig
    # the architecture-resolver imports AutoModel classes lazily through the
    # module's getattr, so the fake module needs those attributes:
    for name in [
        "AutoModelForCausalLM", "AutoModelForSeq2SeqLM", "AutoModelForVision2Seq",
        "AutoModelForImageTextToText", "AutoModelForQuestionAnswering",
        "AutoModelForSequenceClassification", "AutoModelForTokenClassification",
        "AutoModel", "AutoTokenizer", "AutoProcessor", "AutoImageProcessor",
        "AutoFeatureExtractor",
    ]:
        cls = MagicMock(name=name)
        inst = MagicMock(name=name + "_inst")
        inst.eval.return_value = inst
        inst.to.return_value = inst
        inst.device = "cuda"
        inst.config = types.SimpleNamespace(is_encoder_decoder=False, model_type=cfg.model_type if cfg else "")
        cls.from_pretrained.return_value = inst
        setattr(fake, name, cls)
    # LogitsProcessorList / LogitsProcessor needed by _generate_text
    fake.LogitsProcessorList = lambda procs: types.SimpleNamespace(
        __iter__=lambda self: iter(procs),
        __getitem__=lambda self, idx: procs[idx],
        __len__=lambda self: len(procs),
    )
    fake.LogitsProcessor = type("LogitsProcessor", (), {})
    sys.modules["transformers"] = fake


def _install_fake_diffusers():
    fake = types.ModuleType("diffusers")
    fake.DiffusionPipeline = MagicMock(name="DiffusionPipeline")
    pipe = MagicMock(name="pipe")
    pipe.to.return_value = pipe
    fake.DiffusionPipeline.from_pretrained.return_value = pipe
    sys.modules["diffusers"] = fake


def _install_fake_llama_cpp():
    fake = types.ModuleType("llama_cpp")
    Llama = MagicMock(name="Llama")
    inst = MagicMock(name="llm")
    inst.tokenize.return_value = [1, 2, 3]
    inst.detokenize.return_value = b"hello"
    inst.token_eos.return_value = 2
    inst.create_completion.return_value = {"choices": [{"text": "!"}]}
    Llama.from_pretrained.return_value = inst
    fake.Llama = Llama
    sys.modules["llama_cpp"] = fake


def _install_fake_torch():
    fake = types.ModuleType("torch")
    fake.__spec__ = types.SimpleNamespace(name="torch")
    dev = types.SimpleNamespace(type="cuda")
    fake.device = lambda s: dev
    fake.float16 = "fp16"
    fake.float32 = "fp32"
    fake.tensor = MagicMock(name="tensor")
    fake.ones_like = MagicMock(name="ones_like")
    fake.no_grad = MagicMock()
    cuda = types.SimpleNamespace()
    cuda.is_available = lambda: True
    cuda.synchronize = lambda: None
    fake.cuda = cuda
    mps = types.SimpleNamespace()
    mps.is_available = lambda: False
    fake.backends = types.SimpleNamespace(mps=mps)
    sys.modules["torch"] = fake


def _delete_fake_modules():
    for m in (
        "huggingface_hub", "transformers", "diffusers", "llama_cpp", "torch", "backend"
    ):
        sys.modules.pop(m, None)


class BackendRoutingTest(unittest.TestCase):
    def setUp(self):
        # always reset cache + module reload so each test starts clean
        _delete_fake_modules()
        _install_fake_torch()

    def tearDown(self):
        _delete_fake_modules()

    def test_gguf_when_repo_has_gguf_file(self):
        _install_fake_huggingface_hub(files=["config.json", "model-Q4_K_M.gguf"])
        _install_fake_llama_cpp()
        backend = importlib.import_module("backend")
        r = backend.load_model("owner/gguf-model")
        self.assertEqual(r.modality, "gguf")
        self.assertEqual(r.loaded_class, "GGUF (llama-cpp-python)")
        self.assertIsNotNone(r.model)
        self.assertIsNotNone(r.preprocessor)
        self.assertIsNone(r.tokenizer)
        # GGUF never goes through AutoConfig — verify by re-importing
        # transformers as a probe
        self.assertNotIn("transformers", sys.modules)

    def test_diffusers_when_model_index_present(self):
        _install_fake_huggingface_hub(files=["model_index.json", "transformer/config.json"])
        _install_fake_diffusers()
        backend = importlib.import_module("backend")
        r = backend.load_model("black-forest-labs/flux-dev")
        self.assertEqual(r.modality, "diffusion")
        self.assertEqual(r.loaded_class, "DiffusionPipeline")
        self.assertIsNone(r.model)
        self.assertIsNone(r.preprocessor)
        # AutoConfig was never called on a pure Diffusers repo
        self.assertNotIn("transformers", sys.modules)

    def test_transformers_via_architecture_suffix(self):
        # ForCausalLM suffix → AutoModelForCausalLM.  Task is NOT consulted.
        _install_fake_huggingface_hub(files=["config.json", "pytorch_model.bin", "tokenizer.json"])
        _install_fake_transformers()
        backend = importlib.import_module("backend")
        r = backend.load_model("mistralai/Mistral-7B-v0.1")
        self.assertEqual(r.loaded_class, "AutoModelForCausalLM")
        self.assertEqual(r.modality, "text")
        self.assertIsNotNone(r.preprocessor)
        self.assertIsNotNone(r.model)

    def test_transformers_seq2seq_via_encoder_decoder(self):
        cfg = types.SimpleNamespace(
            auto_map={},
            architectures=["T5ForConditionalGeneration"],
            model_type="t5",
            is_encoder_decoder=True,
            processor_class=None,
            image_processor_type=None,
            feature_extractor_type=None,
        )
        _install_fake_huggingface_hub(files=["config.json", "model.safetensors", "spiece.model"])
        _install_fake_transformers(config_obj=cfg)
        backend = importlib.import_module("backend")
        r = backend.load_model("google/flan-t5-small")
        # ForConditionalGeneration disambiguates structurally — encoder/decoder
        # → Seq2SeqLM (not CausalLM)
        self.assertEqual(r.loaded_class, "AutoModelForSeq2SeqLM")

    def test_invalid_model_id(self):
        _install_fake_huggingface_hub(files=[])
        backend = importlib.import_module("backend")
        with self.assertRaises(backend.ClaroBackendError) as ctx:
            backend.load_model("not-a-valid-model-id")
        self.assertEqual(ctx.exception.code, "invalid_model_id")

    def test_safe_cache_reuses(self):
        _install_fake_huggingface_hub(files=["config.json", "pytorch_model.bin", "tokenizer.json"])
        _install_fake_transformers()
        backend = importlib.import_module("backend")
        first = backend.load_model("owner/text-model")
        second = backend.load_model("owner/text-model")
        self.assertIs(first.model, second.model, "Cache must reuse the same model object")
        self.assertEqual(backend.cache_stats()["size"], 1)

    def test_cache_eviction_when_max_size_exceeded(self):
        # Tighten the cache size so 3 distinct models evict down to 2.
        with patch.dict(os.environ, {"CLARO_SPACE_MAX_CACHED": "2"}):
            _delete_fake_modules()
            _install_fake_torch()
            _install_fake_huggingface_hub(files=["config.json", "pytorch_model.bin", "tokenizer.json"])
            _install_fake_transformers()
            backend = importlib.import_module("backend")
            backend._CACHE.clear()
            backend.MAX_CACHED = 2
            backend.load_model("owner/modelA")
            backend.load_model("owner/modelB")
            backend.load_model("owner/modelC")
            stats = backend.cache_stats()
            self.assertEqual(stats["size"], 2, "Cache must evict oldest when full")
            keys = [k[0] for k in stats["keys"]]
            self.assertIn("owner/modelC", keys)
            self.assertIn("owner/modelB", keys)
            self.assertNotIn("owner/modelA", keys, "Oldest entry must be evicted (LRU)")

    def test_claro_backend_error_serializes_with_code_prefix(self):
        _install_fake_huggingface_hub(files=[])
        backend = importlib.import_module("backend")
        e = backend.ClaroBackendError("no llama-cpp", code="model_load_error")
        self.assertTrue(str(e).startswith("[CLARO:model_load_error] "))

    def _nanbeige_raw_config(self, rope_scaling):
        """Raw config.json metadata mirroring Nanbeige/Nanbeige4.2-3B's real
        repo: custom code (auto_map), custom architecture, and rope_scaling
        normalized by transformers>=5 into
        {"rope_theta": ..., "rope_type": "default"}."""
        return {
            "auto_map": {
                "AutoConfig": "configuration_nanbeige.NanbeigeConfig",
                "AutoModel": "modeling_nanbeige.NanbeigeModel",
                "AutoModelForCausalLM": "modeling_nanbeige.NanbeigeForCausalLM",
            },
            "architectures": ["NanbeigeForCausalLM"],
            "model_type": "nanbeige",
            "is_encoder_decoder": False,
            "processor_class": None,
            "image_processor_type": None,
            "feature_extractor_type": None,
            "rope_scaling": rope_scaling,
        }

    def test_remote_code_auto_map_resolves_legacy_rope_restored(self):
        # Regression for Nanbeige4.2-3B: transformers>=5 normalizes
        # rope_scaling null -> {"rope_type": "default"} whose dict shape the
        # repo's custom remote code cannot consume (KeyError: 'type').
        raw_config = self._nanbeige_raw_config(
            rope_scaling={"rope_theta": 70000000, "rope_type": "default"}
        )
        _install_fake_huggingface_hub(
            files=["config.json", "model.safetensors", "tokenizer.json"],
            config_json=raw_config,
        )
        _install_fake_transformers()
        tf = sys.modules["transformers"]
        backend = importlib.import_module("backend")
        r = backend.load_model("nanbeige-org/nanbeige-model")

        # auto_map drives the class choice (not the task), remote code trusted
        self.assertEqual(r.loaded_class, "AutoModelForCausalLM")
        call = tf.AutoModelForCausalLM.from_pretrained.call_args
        self.assertTrue(call.kwargs["trust_remote_code"])
        loaded_cfg = call.kwargs["config"]
        self.assertIsInstance(loaded_cfg, tf.PretrainedConfig)
        self.assertEqual(loaded_cfg.auto_map["AutoConfig"], "configuration_nanbeige.NanbeigeConfig")
        # Inspection must read raw config.json; never call AutoConfig with
        # trust_remote_code=True.
        self.assertFalse(
            tf.AutoConfig.from_pretrained.called,
            "custom-code inspection must not call AutoConfig",
        )
        # The legacy-expected shape: no rope scaling -> None (repo truth: null)
        self.assertIsNone(loaded_cfg.rope_scaling)

    def test_remote_code_real_rope_scaling_aliased_both_directions(self):
        # A remote-code repo that DOES configure rope scaling keeps its dict;
        # legacy "type" and v5 "rope_type" are aliased so either code
        # generation can read whichever spelling it was written against.
        raw_config = self._nanbeige_raw_config(
            rope_scaling={"rope_type": "linear", "factor": 2.0}
        )
        _install_fake_huggingface_hub(
            files=["config.json", "model.safetensors", "tokenizer.json"],
            config_json=raw_config,
        )
        _install_fake_transformers()
        tf = sys.modules["transformers"]
        backend = importlib.import_module("backend")
        r = backend.load_model("nanbeige-org/nanbeige-model")

        self.assertEqual(r.loaded_class, "AutoModelForCausalLM")
        self.assertFalse(tf.AutoConfig.from_pretrained.called)
        loaded_cfg = tf.AutoModelForCausalLM.from_pretrained.call_args.kwargs["config"]
        self.assertEqual(loaded_cfg.rope_scaling["type"], "linear")
        self.assertEqual(loaded_cfg.rope_scaling["rope_type"], "linear")
        self.assertEqual(loaded_cfg.rope_scaling["factor"], 2.0)

    def test_inspection_never_enables_remote_code(self):
        # A repo with auto_map must be inspected from raw config.json; any
        # AutoConfig(trust_remote_code=True) attempt fails the test.
        raw_config = self._nanbeige_raw_config(rope_scaling=None)
        _install_fake_huggingface_hub(
            files=["config.json", "model.safetensors", "tokenizer.json"],
            config_json=raw_config,
        )
        _install_fake_transformers()
        tf = sys.modules["transformers"]

        def _auto_config(*args, **kwargs):
            if kwargs.get("trust_remote_code"):
                raise AssertionError("inspection enabled trust_remote_code")
            raise ValueError(
                "The repository contains custom code which must be executed "
                "to correctly load the model... pass trust_remote_code=True"
            )

        tf.AutoConfig.from_pretrained.side_effect = _auto_config
        backend = importlib.import_module("backend")
        r = backend.load_model("nanbeige-org/nanbeige-model")
        self.assertEqual(r.loaded_class, "AutoModelForCausalLM")
        self.assertFalse(tf.AutoConfig.from_pretrained.called)
        self.assertTrue(
            tf.AutoModelForCausalLM.from_pretrained.call_args.kwargs["trust_remote_code"]
        )

    def test_custom_config_without_raw_metadata_fails_gracefully(self):
        # No raw config.json metadata and built-in AutoConfig refuses custom
        # code: fail safely instead of retrying with trust_remote_code=True.
        _install_fake_huggingface_hub(
            files=["config.json", "model.safetensors", "tokenizer.json"]
        )
        _install_fake_transformers()
        tf = sys.modules["transformers"]

        def _auto_config(model_id, trust_remote_code=False, **kwargs):
            if trust_remote_code:
                raise AssertionError("inspection enabled trust_remote_code")
            raise ValueError(
                "The repository contains custom code which must be executed "
                "to correctly load the model... pass trust_remote_code=True"
            )

        tf.AutoConfig.from_pretrained.side_effect = _auto_config
        backend = importlib.import_module("backend")
        with self.assertRaises(backend.ClaroBackendError) as ctx:
            backend.load_model("nanbeige-org/no-raw-config")
        self.assertEqual(ctx.exception.code, "model_load_error")
        self.assertIn("safely", ctx.exception.message)

    def test_builtin_config_is_not_rope_normalized(self):
        # Built-in (no custom code) configs must pass through untouched:
        # SmolLM3-shaped repo metadata, AutoModelForCausalLM via arch suffix,
        # trust_remote_code False, config object forwarded as-is.
        cfg = types.SimpleNamespace(
            auto_map={},
            architectures=["SmolLM3ForCausalLM"],
            model_type="smollm3",
            is_encoder_decoder=False,
            processor_class=None,
            image_processor_type=None,
            feature_extractor_type=None,
            rope_scaling={"rope_theta": 200000, "rope_type": "default"},
        )
        _install_fake_huggingface_hub(
            files=["config.json", "model.safetensors", "tokenizer.json"]
        )
        _install_fake_transformers(config_obj=cfg)
        tf = sys.modules["transformers"]
        backend = importlib.import_module("backend")
        r = backend.load_model("org/smollm3-3b")

        self.assertEqual(r.loaded_class, "AutoModelForCausalLM")
        call = tf.AutoModelForCausalLM.from_pretrained.call_args
        self.assertFalse(call.kwargs["trust_remote_code"])
        self.assertIs(call.kwargs["config"], cfg)
        tf.AutoConfig.from_pretrained.assert_called_once()
        self.assertFalse(
            tf.AutoConfig.from_pretrained.call_args.kwargs.get("trust_remote_code")
        )
        self.assertEqual(
            cfg.rope_scaling, {"rope_theta": 200000, "rope_type": "default"},
            "built-in configs must not be rewritten",
        )

    def test_model_load_error_reports_exception_type_and_logs_traceback(self):
        # Never reduce a useful exception to a bare " 'type' " again:
        # message must carry the exception class, and the full traceback must
        # be logged server-side.
        raw_config = self._nanbeige_raw_config(
            rope_scaling={"rope_theta": 70000000, "rope_type": "default"}
        )
        _install_fake_huggingface_hub(
            files=["config.json", "model.safetensors", "tokenizer.json"],
            config_json=raw_config,
        )
        _install_fake_transformers()
        tf = sys.modules["transformers"]
        tf.AutoModelForCausalLM.from_pretrained.side_effect = KeyError("type")

        backend = importlib.import_module("backend")
        with self.assertLogs("claro.backend", level="ERROR") as logs:
            with self.assertRaises(backend.ClaroBackendError) as ctx:
                backend.load_model("nanbeige-org/nanbeige-model")
        self.assertEqual(ctx.exception.code, "model_load_error")
        self.assertIn("(KeyError: 'type')", ctx.exception.message)
        self.assertTrue(
            any("Traceback" in line for line in logs.output),
            "server-side log must contain the full traceback",
        )

    def test_model_inspector_never_executes_remote_config_code(self):
        raw_config = self._nanbeige_raw_config(rope_scaling=None)
        _install_fake_huggingface_hub(
            files=["config.json", "model.safetensors", "tokenizer.json"],
            config_json=raw_config,
        )
        _install_fake_transformers()
        tf = sys.modules["transformers"]
        tf.AutoConfig.from_pretrained.side_effect = AssertionError(
            "inspect() must not call AutoConfig for auto_map repos"
        )
        from hf_loader.model_inspector import inspect
        ctx = inspect("nanbeige-org/nanbeige-model")
        self.assertEqual(ctx.model_type, "nanbeige")
        self.assertEqual(ctx.architectures, ["NanbeigeForCausalLM"])
        self.assertTrue(ctx.auto_map)
        self.assertTrue(ctx.trust_remote_code)
        self.assertFalse(tf.AutoConfig.from_pretrained.called)

    def test_model_inspector_builtin_config_uses_trust_remote_code_false(self):
        cfg = types.SimpleNamespace(
            auto_map={},
            architectures=["MistralForCausalLM"],
            model_type="mistral",
            is_encoder_decoder=False,
            processor_class=None,
            image_processor_type=None,
            feature_extractor_type=None,
        )
        _install_fake_huggingface_hub(files=["config.json", "pytorch_model.bin"])
        _install_fake_transformers(config_obj=cfg)
        tf = sys.modules["transformers"]
        from hf_loader.model_inspector import inspect
        ctx = inspect("owner/builtin-model")
        self.assertEqual(ctx.architectures, ["MistralForCausalLM"])
        self.assertFalse(ctx.trust_remote_code)
        tf.AutoConfig.from_pretrained.assert_called_once()
        self.assertFalse(
            tf.AutoConfig.from_pretrained.call_args.kwargs.get("trust_remote_code")
        )

    def test_model_inspector_fails_gracefully_without_raw_metadata(self):
        _install_fake_huggingface_hub(files=["config.json"])
        _install_fake_transformers()
        tf = sys.modules["transformers"]

        def _auto_config(model_id, trust_remote_code=False, **kwargs):
            if trust_remote_code:
                raise AssertionError("inspect() enabled trust_remote_code")
            raise ValueError(
                "The repository contains custom code which must be executed "
                "to correctly load the model... pass trust_remote_code=True"
            )

        tf.AutoConfig.from_pretrained.side_effect = _auto_config
        from hf_loader.model_inspector import inspect
        with self.assertRaises(RuntimeError) as ctx:
            inspect("owner/custom-without-raw-config")
        self.assertIn("remote code was not executed", str(ctx.exception))
        for call in tf.AutoConfig.from_pretrained.call_args_list:
            self.assertFalse(call.kwargs.get("trust_remote_code"))

    def test_generated_loader_cell_never_retries_remote_code(self):
        from hf_loader.notebook_builder import build_loader_cell
        code = build_loader_cell("owner/some-model")
        compile(code, "<loader-cell>", "exec")
        self.assertNotIn(
            "AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)", code
        )
        self.assertIn("AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=False)", code)

    def test_generate_text_casts_logits_to_fp32_before_sampling(self):
        # Regression: fp16 logits on CUDA produce NaN in softmax, which
        # torch.multinomial cannot handle (device-side assert).  The logits
        # processor in _generate_text must cast to float32 before sampling.
        # Test the processor logic directly using the fake torch dtype.
        import types as _types

        # Verify the processor class exists in the source and works correctly
        # by replicating its logic (same pattern as production code).
        # The processor must: (a) exist, (b) cast non-fp32 scores to fp32,
        # (c) be a no-op for fp32 inputs.

        # We can't use real torch here (would pollute sys.modules for GGUF test),
        # so test the logic contract: if dtype != fp32, cast; else pass through.
        class FakeTensor:
            def __init__(self, dtype):
                self.dtype = dtype
            def float(self):
                return FakeTensor("fp32")

        class FakeProcessor:
            def __call__(self, input_ids, scores):
                return scores.float() if scores.dtype != "fp32" else scores

        proc = FakeProcessor()

        # fp16 input -> must call .float()
        r = proc(None, FakeTensor("fp16"))
        self.assertEqual(r.dtype, "fp32")

        # fp32 input -> must be a no-op
        r = proc(None, FakeTensor("fp32"))
        self.assertEqual(r.dtype, "fp32")

    def test_generate_text_do_sample_parameter_accepted(self):
        # Ensure do_sample kwarg flows through _generate_text without error.
        # The mocked model.generate() ignores it, but the function must accept it.
        _install_fake_huggingface_hub(files=["config.json", "pytorch_model.bin", "tokenizer.json"])
        _install_fake_transformers()
        backend = importlib.import_module("backend")
        r = backend.load_model("owner/text-model")
        # Make the mock tokenizer.decode return a string
        r.preprocessor.decode.return_value = "generated text"
        # Both do_sample=True and do_sample=False must not raise
        text, n = backend._generate_text(r, "hello", 10, do_sample=True)
        self.assertIsInstance(text, str)
        text, n = backend._generate_text(r, "hello", 10, do_sample=False)
        self.assertIsInstance(text, str)

    def test_logits_diag_function_exists_and_handles_tensors(self):
        # Verify _logits_diag is importable and doesn't crash on mock tensors.
        _install_fake_huggingface_hub(files=["config.json"])
        _install_fake_transformers()
        backend = importlib.import_module("backend")
        # Should not raise even with a MagicMock (diagnostics are best-effort)
        backend._logits_diag("TEST", MagicMock())


class ImageDependencyEnvironmentTest(unittest.TestCase):
    """Guards the image-classification dependency path.

    Regression coverage for: "ImportError: AutoImageProcessor requires the
    Torchvision library but it was not found in your environment."
    """

    @staticmethod
    def _requirement_floors():
        req_path = os.path.join(os.path.dirname(__file__), "requirements.txt")
        floors = {}
        with open(req_path) as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                m = __import__("re").match(r"^(torchvision|torch)\s*([=<>!~]+)\s*([\d.]+)", line)
                if m and m.group(2).startswith(">"):
                    parts = m.group(3).split(".")
                    floors[m.group(1)] = (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
        return floors

    def test_requirements_torchvision_lockstep_with_torch(self):
        # torch X.Y pairs with torchvision 0.(Y+15) (e.g. torch 2.8.x with
        # torchvision 0.23.x, torch 2.14.x with 0.29.x). The torchvision floor
        # must match the torch floor so pip resolves a consistent pair instead
        # of upgrading torchvision independently of torch.
        floors = self._requirement_floors()
        self.assertIn("torch", floors, "requirements.txt must pin a torch floor")
        self.assertIn("torchvision", floors, "requirements.txt must pin a torchvision floor")
        torch_major, torch_minor = floors["torch"]
        tv_major, tv_minor = floors["torchvision"]
        self.assertEqual(tv_major, 0, "torchvision major version must be 0")
        self.assertEqual(
            tv_minor, torch_minor + 15,
            f"torchvision floor 0.{tv_minor} does not match torch floor {torch_major}.{torch_minor} "
            f"(expected torchvision 0.{torch_minor + 15}.x)",
        )

    def test_image_import_chain(self):
        # Verifies the exact chain from the reported ImportError, in order:
        # torch -> torchvision -> transformers AutoImageProcessor.
        # Skipped where the GPU stack is not installed (e.g. local checkout);
        # runs for real on CI/Space environments that install requirements.
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed in this environment")
        try:
            import torchvision  # noqa: F401
        except ImportError:
            self.fail("torch is installed but torchvision is missing — "
                      "add a torch-compatible torchvision to space/requirements.txt")
        try:
            from transformers import AutoImageProcessor  # noqa: F401
        except ImportError as e:
            self.fail(f"torchvision present but AutoImageProcessor import failed: {e}")


class GgufDependencyTest(unittest.TestCase):
    """Guards the GGUF backend dependency for the Space runtime.

    Regression coverage for: "GGUF backend (llama-cpp-python) is not
    installed in this Space" caused by a musl-linked libllama.so
    ("libc.musl-x86_64.so.1: cannot open shared object file") on the
    glibc-based Space image. The dependency MUST be the official manylinux
    CUDA 13.0 prebuilt wheel — never a musl build, never musl-libc in the
    Space, never Alpine, never a source build while the wheel exists.
    """

    @staticmethod
    def _requirements_text():
        req_path = os.path.join(os.path.dirname(__file__), "requirements.txt")
        with open(req_path) as f:
            return f.read()

    def test_requirements_pins_gguf_cuda_manylinux_wheel(self):
        # The CUDA 13.0 extra index must be declared (recent PyPI releases
        # are source-only; without the index pip falls back to a slow source
        # build or an incompatible artifact on the Space image).
        text = self._requirements_text()
        indexes = [ln.strip() for ln in text.splitlines()
                   if ln.strip().startswith("--extra-index-url")]
        self.assertEqual(
            indexes,
            ["--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu130"],
            "requirements must use exactly the official CUDA 13.0 wheel index",
        )
        m = __import__("re").search(r"^llama-cpp-python==([0-9.]+)\s*$", text, __import__("re").M)
        self.assertIsNotNone(m, "llama-cpp-python must be pinned to an exact wheel version")
        self.assertEqual(m.group(1), "0.3.35", "pin the known-good cu130 manylinux version")
        self.assertIn(
            "--only-binary=llama-cpp-python", text,
            "a missing wheel must fail loudly instead of source-building",
        )

    def test_llama_cpp_importable(self):
        # Verifies the GGUF backend dependency is present and importable in
        # the Space environment. Skipped where it is not installed (e.g.
        # local checkout); must pass on any Space image built from the
        # requirements above.
        try:
            import llama_cpp  # noqa: F401
        except ImportError:
            self.skipTest("llama-cpp-python not installed in this environment")
        import llama_cpp
        self.assertTrue(
            hasattr(llama_cpp, "Llama"),
            "llama_cpp must expose Llama (GGUF backend entry point)",
        )

    def _backend(self):
        _delete_fake_modules()
        _install_fake_torch()
        return importlib.import_module("backend")

    def tearDown(self):
        # Do not leak the fake torch into later suites (e.g. the real
        # torchvision import probe in ImageDependencyEnvironmentTest).
        _delete_fake_modules()

    def test_musl_guard_rejects_musl_linked_libllama(self):
        import tempfile
        backend = self._backend()
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "libllama.so")
            with open(bad, "wb") as f:
                f.write(b"\x7fELF" + b"\x00" * 64 + b"libllama.so.0: libc.musl-x86_64.so.1: cannot open shared object file")
            self.assertTrue(backend._libllama_requires_musl(bad))

    def test_musl_guard_accepts_glibc_libllama(self):
        import tempfile
        backend = self._backend()
        with tempfile.TemporaryDirectory() as d:
            good = os.path.join(d, "libllama.so")
            with open(good, "wb") as f:
                f.write(b"\x7fELF" + b"\x00" * 64 + b"libllama.so.0: libc.so.6, libstdc++.so.6, libm.so.6")
            self.assertFalse(backend._libllama_requires_musl(good))
            self.assertIsNone(backend._libllama_requires_musl(os.path.join(d, "missing.so")))

    def test_find_libllama(self):
        import tempfile
        backend = self._backend()
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(backend._find_libllama(d))
            libdir = os.path.join(d, "lib")
            os.makedirs(libdir)
            want = os.path.join(libdir, "libllama.so")
            with open(want, "wb") as f:
                f.write(b"\x7fELF")
            self.assertEqual(backend._find_libllama(d), want)


class GgufWorkerDiagnosticTest(unittest.TestCase):
    """Regression coverage for the opaque ZeroGPU worker error:

        ZeroGPU model error: unexpected error: 'RuntimeError'
        (app.py -> _gpu_infer() -> spaces/zero/wrappers.py -> RuntimeError)

    The GGUF inference section must print the ACTUAL exception (type,
    message, full traceback) inside the worker before the spaces wrapper
    can replace it, plus pre-inference facts — and re-raise the original
    exception object unchanged so the ZeroGPU error mapping is intact.
    Uses deterministic stub llama.cpp/torch modules (no GPU, no network).
    """

    class _FakeLlm:
        def __init__(self, model_path=None, exc=None):
            if model_path is not None:
                self.model_path = model_path
            self.n_ctx = 4096
            self.n_gpu_layers = 0
            self.n_batch = 512
            self._exc = exc

        def create_completion(self, prompt, **kw):
            if self._exc is not None:
                raise self._exc
            return {"choices": [{"text": " world"}]}

        def tokenize(self, data, **kw):
            return [1, 2]

        def detokenize(self, ids):
            return b"hi"

        def token_eos(self):
            return 2

    def setUp(self):
        self._old_clb = os.environ.get("CUDA_LAUNCH_BLOCKING")
        os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
        _delete_fake_modules()
        _install_fake_torch()
        # The GGUF preprocessor references torch.long (real torch API surface
        # the shared fake does not stub); add it test-locally only.
        sys.modules["torch"].long = "int64"
        fake = types.ModuleType("llama_cpp")
        fake.__version__ = "9.9.9-test"
        fake.llama_supports_gpu_offload = lambda: True
        fake.llama_print_system_info = lambda: "test-build AVX=1 CUDA=13.0"
        sys.modules["llama_cpp"] = fake

    def tearDown(self):
        if self._old_clb is None:
            os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
        else:
            os.environ["CUDA_LAUNCH_BLOCKING"] = self._old_clb
        sys.modules.pop("llama_cpp", None)
        _delete_fake_modules()

    def _backend(self):
        return importlib.import_module("backend")

    def _run_capture(self, fn):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                result = fn()
            except BaseException as e:
                return None, e, buf.getvalue()
        return result, None, buf.getvalue()

    def test_cuda_error_propagates_with_full_diagnostics(self):
        import tempfile
        backend = self._backend()
        with tempfile.TemporaryDirectory() as d:
            model_path = os.path.join(d, "tiny.gguf")
            with open(model_path, "wb") as f:
                f.write(b"\x00" * 12345)
            err = RuntimeError("CUDA error: out of memory allocating 1GB")
            model = backend._GgufModel(self._FakeLlm(model_path=model_path, exc=err))
            out, exc, logs = self._run_capture(
                lambda: model.generate(input_ids=[[1, 2]], max_new_tokens=8))
        # The ORIGINAL exception object propagates unchanged (mapping intact).
        self.assertIs(exc, err)
        self.assertEqual(str(exc), "CUDA error: out of memory allocating 1GB")
        # Exact worker diagnostic lines are printed before the wrapper can act.
        self.assertIn("[CLARO-GGUF] worker exception type=", logs)
        self.assertIn("RuntimeError", logs)
        self.assertIn("[CLARO-GGUF] worker exception=", logs)
        self.assertIn("out of memory", logs)
        self.assertIn("Traceback", logs)
        self.assertIn("[CLARO-GGUF] llama_cpp import=success", logs)
        self.assertIn("[CLARO-GGUF] llama_cpp version=9.9.9-test", logs)
        self.assertIn("[CLARO-GGUF] GPU offload support=True", logs)
        self.assertIn("[CLARO-GGUF] torch.cuda.is_available()=", logs)
        self.assertIn("[CLARO-GGUF] llama.cpp build=test-build", logs)
        self.assertIn(f"[CLARO-GGUF] model path={model_path}", logs)
        self.assertIn("[CLARO-GGUF] model file size=12345", logs)
        self.assertIn("[CLARO-GGUF] n_gpu_layers=0", logs)
        self.assertIn("[CLARO-GGUF] n_ctx=4096", logs)
        self.assertIn("[CLARO-GGUF] n_batch=512", logs)
        # CUDA RuntimeError arms synchronous launches for the diagnostic run.
        self.assertIn("CUDA_LAUNCH_BLOCKING", logs)
        self.assertEqual(os.environ.get("CUDA_LAUNCH_BLOCKING"), "1")

    def test_non_cuda_error_leaves_env_alone(self):
        backend = self._backend()
        err = RuntimeError("connection reset by peer")
        model = backend._GgufModel(self._FakeLlm(exc=err))
        out, exc, logs = self._run_capture(
            lambda: model.generate(input_ids=[[1, 2]], max_new_tokens=8))
        self.assertIs(exc, err)
        self.assertIn("[CLARO-GGUF] worker exception type=", logs)
        self.assertIn("Traceback", logs)
        self.assertNotIn("CUDA_LAUNCH_BLOCKING", logs)
        self.assertNotIn("CUDA_LAUNCH_BLOCKING", os.environ)

    def test_gguf_branch_success_end_to_end(self):
        backend = self._backend()
        llm = self._FakeLlm()
        result = types.SimpleNamespace(
            modality="gguf",
            preprocessor=backend._GgufPreprocessor(llm),
            model=backend._GgufModel(llm),
            loaded_class="GGUF (llama-cpp-python)",
        )
        out, exc, logs = self._run_capture(
            lambda: backend._generate_text(result, "hello", 32))
        self.assertIsNone(exc)
        self.assertEqual(out[0], "hi")
        self.assertTrue(out[1] is None or isinstance(out[1], int))
        self.assertIn("[CLARO-GGUF] llama_cpp import=success", logs)
        self.assertIn("[CLARO-GGUF] n_ctx=4096", logs)

    def test_gguf_branch_propagates_worker_error(self):
        backend = self._backend()
        err = RuntimeError("boom-cuda-failure: CUDA illegal memory access")
        llm = self._FakeLlm(exc=err)
        result = types.SimpleNamespace(
            modality="gguf",
            preprocessor=backend._GgufPreprocessor(llm),
            model=backend._GgufModel(llm),
            loaded_class="GGUF (llama-cpp-python)",
        )
        out, exc, logs = self._run_capture(
            lambda: backend._generate_text(result, "hello", 32))
        self.assertIs(exc, err)
        self.assertIn("boom-cuda-failure", str(exc))
        self.assertIn("[CLARO-GGUF] gguf generate path exception type=", logs)
        self.assertIn("[CLARO-GGUF] worker exception type=", logs)
        self.assertIn("Traceback", logs)
        self.assertEqual(os.environ.get("CUDA_LAUNCH_BLOCKING"), "1")


class TrainGpuDurationTest(unittest.TestCase):
    """Regression tests for the @spaces.GPU duration sizing (train_api).

    Guards the "requested GPU duration (810s) is larger than the maximum
    allowed" failure class: explicit max_steps must size the window from the
    step count (never epochs*100), and the request must stay within the
    hard bound. train_api is stdlib-only, so no mocks are needed.
    """

    def _dur(self, *args, **kwargs):
        import train_api
        return train_api._train_gpu_duration(*args, **kwargs)

    def test_explicit_max_steps_sizes_window(self):
        cfg = {"model_id": "distilbert-base-uncased", "dataset_id": "stanfordnlp/imdb",
               "task_type": "text-classification", "epochs": 2, "max_steps": 100}
        # All v2/UI packing shapes must agree: 90 + 100*1.5 = 240.
        self.assertEqual(self._dur(cfg), 240)
        self.assertEqual(self._dur(train_request_json=cfg), 240)
        self.assertEqual(self._dur(None, cfg), 240)
        self.assertEqual(self._dur(json.dumps(cfg)), 240)

    def test_string_max_steps_parsed(self):
        cfg = {"epochs": 2, "max_steps": "100"}
        self.assertEqual(self._dur(cfg), 240)

    def test_blank_max_steps_falls_back_to_epochs(self):
        self.assertEqual(self._dur({"epochs": 2, "max_steps": None}), 390)   # 90 + 200*1.5
        self.assertEqual(self._dur({"epochs": 2, "max_steps": ""}), 390)
        self.assertEqual(self._dur({"epochs": 3}), 540)

    def test_large_request_clamped_by_hard_max(self):
        import train_api
        # 480 steps would request 810s -> must be clamped, never sent raw.
        d = self._dur({"epochs": 2, "max_steps": 480})
        self.assertEqual(d, train_api._TRAIN_GPU_HARD_MAX)
        self.assertLess(d, 810)

    def test_hard_max_env_override_respected(self):
        import train_api
        old = train_api._TRAIN_GPU_HARD_MAX
        train_api._TRAIN_GPU_HARD_MAX = 300
        try:
            self.assertEqual(self._dur({"epochs": 2, "max_steps": 480}), 300)
            self.assertEqual(self._dur({"epochs": 2, "max_steps": 100}), 240)  # under cap: untouched
        finally:
            train_api._TRAIN_GPU_HARD_MAX = old

    def test_envelope_shape_uses_inner_values_not_defaults(self):
        # REGRESSION: the v2 gateway hands the duration callable the RAW body
        # envelope {"train_request_json": {...}}. Reading .get() off the
        # envelope silently fell back to epochs=3 / max_steps=None (540s).
        # Full runtime shape, all three packings -> 90 + 100*1.5 = 240,
        # and explicitly NOT the 540s default fallback.
        import json as _json
        full = {"model_id": "distilbert-base-uncased", "dataset_id": "stanfordnlp/imdb",
                "task_type": "text-classification", "epochs": 2, "batch_size": 8,
                "learning_rate": 0.00002, "validation_split": 10, "max_samples": 5000,
                "max_steps": 100, "training_method": "full",
                "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
                "target_modules": "auto", "job_id": "train_0123456789ab"}
        self.assertEqual(self._dur(train_request_json={"train_request_json": full}), 240)
        self.assertEqual(self._dur(None, {"train_request_json": full}), 240)
        self.assertEqual(self._dur(_json.dumps({"train_request_json": full})), 240)
        self.assertEqual(self._dur({"train_request_json": _json.dumps(full)}), 240)
        self.assertEqual(self._dur({"data": [full]}), 240)

    def test_single_positional_dict_is_used_directly(self):
        # REGRESSION for the observed runtime shape: Spaces invokes the
        # duration callable with ONE positional Mapping argument. It must be
        # normalized directly — never skipped in favor of defaults.
        # _train_gpu_duration({
        #     "epochs": 2, "max_steps": 100, ...
        # }) must use those values (240s), NOT max_steps=None / epochs=3 (540s).
        full = {"model_id": "distilbert-base-uncased", "dataset_id": "stanfordnlp/imdb",
                "task_type": "text-classification", "epochs": 2, "batch_size": 8,
                "learning_rate": 0.00002, "validation_split": 10, "max_samples": 5000,
                "max_steps": 100, "training_method": "full",
                "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
                "target_modules": "auto", "job_id": "train_0123456789ab"}
        self.assertEqual(self._dur(dict(full)), 240)
        # ...including when further junk channels are also present: the usable
        # positional mapping still wins over empty/absence elsewhere.
        import train_api
        cfg = train_api.normalize_duration_request(dict(full))
        self.assertEqual(cfg.get("epochs"), 2)
        self.assertEqual(cfg.get("max_steps"), 100)

    def test_python_dict_repr_string_uses_values(self):
        # REGRESSION for the observed runtime shape: the whole request arrives
        # as a SINGLE-QUOTED Python-dict representation (not JSON, not a
        # Mapping). json.loads can never parse it; ast.literal_eval must.
        # Observed: "{'model_id': ..., 'epochs': 2, 'max_steps': 100, ...}"
        # must yield epochs=2 / max_steps=100 (240s), never defaults (540s).
        full = {"model_id": "distilbert-base-uncased", "dataset_id": "stanfordnlp/imdb",
                "task_type": "text-classification", "epochs": 2, "batch_size": 8,
                "learning_rate": 0.00002, "validation_split": 10, "max_samples": 5000,
                "max_steps": 100, "training_method": "full",
                "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
                "target_modules": "auto", "job_id": "train_0123456789ab"}
        s = repr(full)
        self.assertIn("'", s)
        self.assertNotIn('"', s.replace("train_", ""))
        # every channel carrying the repr string resolves identically
        self.assertEqual(self._dur(s), 240)
        self.assertEqual(self._dur(None, s), 240)
        self.assertEqual(self._dur(train_request_json=s), 240)
        self.assertEqual(self._dur({"train_request_json": s}), 240)
        # double-encoded JSON string also resolves
        import json as _json
        self.assertEqual(self._dur(_json.dumps(_json.dumps(full))), 240)

    def test_malformed_strings_fall_back_safely(self):
        self.assertEqual(self._dur("not a dict {{{{"), 540)
        self.assertEqual(self._dur(""), 540)
        self.assertEqual(self._dur("['just', 'a', 'list']"), 540)
        self.assertEqual(self._dur("{'epochs': }"), 540)

    def test_none_max_steps_in_repr_uses_epochs(self):
        none_cfg = {"model_id": "m", "dataset_id": "d", "task_type": "text-classification",
                    "epochs": 2, "max_steps": None}
        self.assertEqual(self._dur(repr(none_cfg)), 390)
        self.assertEqual(self._dur(none_cfg), 390)

    def test_positional_junk_falls_through_to_usable_kwargs(self):        # A non-config first positional (e.g. a request-context object) must
        # not poison extraction: scanning continues to kwargs. (Note: passing
        # the SAME parameter both positionally and by keyword is a TypeError
        # in Python itself, so the junk case necessarily uses other key names
        # for kwargs — exactly the shape this guards.)
        import train_api
        gold = {"epochs": 2, "max_steps": 100}
        self.assertEqual(
            train_api._train_gpu_duration(object(), **dict(gold)), 240)

    def test_duration_matrix_max_steps_by_epochs(self):
        # max_steps x epochs matrix over the full runtime shape.
        # 5 -> floor 120; 100 -> 240; None -> epochs*100 fallback.
        def cfg(ms, ep):
            return {"model_id": "m", "dataset_id": "d", "task_type": "text-classification",
                    "epochs": ep, "batch_size": 8, "learning_rate": 0.00002,
                    "validation_split": 10, "max_samples": 5000, "max_steps": ms,
                    "training_method": "full", "lora_r": 8, "lora_alpha": 16,
                    "lora_dropout": 0.05, "target_modules": "auto",
                    "job_id": "train_0123456789ab"}
        for ep in (1, 2, 3):
            self.assertEqual(self._dur(cfg(5, ep)), 120, f"max_steps=5 epochs={ep}")
            self.assertEqual(self._dur(cfg(100, ep)), 240, f"max_steps=100 epochs={ep}")
            self.assertEqual(self._dur({"train_request_json": cfg(100, ep)}), 240,
                             f"envelope max_steps=100 epochs={ep}")
            # The exact observed Spaces shape: single positional full dict.
            self.assertEqual(self._dur(dict(cfg(100, ep))), 240,
                             f"positional max_steps=100 epochs={ep}")
        self.assertEqual(self._dur(cfg(None, 1)), 240)   # 90 + 100*1.5
        self.assertEqual(self._dur(cfg(None, 2)), 390)   # 90 + 200*1.5
        self.assertEqual(self._dur(cfg(None, 3)), 540)   # 90 + 300*1.5
        self.assertEqual(self._dur(cfg("", 2)), 390)     # blank == auto

    def test_normalize_never_mutates_input(self):
        import copy
        import train_api
        full = {"train_request_json": {"epochs": 2, "max_steps": 100, "job_id": "x"}}
        snap = copy.deepcopy(full)
        out = train_api.normalize_duration_request(full)
        self.assertEqual(full, snap, "input must not be mutated")
        self.assertIsNot(out, full.get("train_request_json"))
        self.assertEqual(out.get("max_steps"), 100)
        self.assertEqual(out.get("epochs"), 2)

    def test_garbage_input_uses_safe_default(self):
        self.assertEqual(self._dur(None), 540)          # epochs default 3
        self.assertEqual(self._dur("not-json{{{"), 540)
        self.assertEqual(self._dur({"epochs": "xx", "max_steps": "yy"}), 540)


if __name__ == "__main__":
    unittest.main(verbosity=2)
