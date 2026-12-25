"""Dataset ingestion, profiling, and view transforms for tabular ML.

Supported sources: CSV/TSV/JSON text upload, Hugging Face dataset reference.
Datasets live under ml_workspaces/<ws_id>/{data.csv,profile.json,manifest.json}.
Raw frames are NEVER stored in notebook localStorage; only the manifest is.
"""
import hashlib
import io
import json
import os
import traceback

import numpy as np
import pandas as pd

MAX_PREVIEW_ROWS = 100


# ── Structured failure diagnostics ──────────────────────────────────────
# Allowlist-built ONLY: no environment variables, no tokens, no stderr text.
# Filesystem paths listed here are our own artifacts and the HF cache dir
# (required observability for disk-quota diagnosis); free space comes from
# os.statvfs on those paths. Full tracebacks stay on stderr, never here.

def _statvfs_diag(p):
    # statvfs the nearest existing ancestor: the target file may not exist
    # yet (a failed create IS the failure being diagnosed).
    try:
        cur = str(p)
        while cur and not os.path.exists(cur):
            nxt = os.path.dirname(cur)
            if nxt == cur:
                break
            cur = nxt
        st = os.statvfs(cur or str(p))
        return {
            'path': str(p),
            'free_bytes': int(st.f_bavail) * int(st.f_frsize),
            'total_bytes': int(st.f_blocks) * int(st.f_frsize),
        }
    except Exception:
        return {'path': str(p), 'statvfs_error': 'unavailable'}


def _cause_chain(exc, max_depth=4):
    # exc itself first, then __cause__ (preferred) / __context__ links.
    chain, seen, cur = [], set(), exc
    while cur is not None and id(cur) not in seen and len(chain) < max_depth:
        seen.add(id(cur))
        chain.append({'type': type(cur).__name__,
                      'message': str(cur).strip().split('\n')[0][:300]})
        cur = getattr(cur, '__cause__', None) or getattr(cur, '__context__', None)
    return chain


def _hf_cache_paths():
    # Library-derived cache directories only (never env var values).
    paths = []
    try:
        from datasets import config as _dscfg
        for attr in ('HF_DATASETS_CACHE', 'DOWNLOADED_DATASETS_PATH',
                     'DEFAULT_CACHE_PATH'):
            p = getattr(_dscfg, attr, None)
            if p:
                paths.append(str(p))
    except Exception:
        pass
    return paths


def _build_diagnostics(exc, failing_operation, extra_paths=()):
    # OSError carries the exact failing path/errno (Errno 122 etc.).
    chain = _cause_chain(exc)
    deepest = chain[-1] if chain else {'type': type(exc).__name__,
                                       'message': str(exc)[:300]}
    paths, seen = [], set()

    def _add(p):
        p = str(p)
        if p and p not in seen:
            seen.add(p)
            paths.append(p)

    _add(getattr(exc, 'filename', None) or '')
    for p in extra_paths:
        _add(p)
    for p in _hf_cache_paths():
        _add(p)
    disk = [_statvfs_diag(p) for p in paths[:4]]
    diag = {
        'error_type': chain[0]['type'] if chain else type(exc).__name__,
        'error_message': chain[0]['message'] if chain else str(exc)[:300],
        'root_cause_type': deepest['type'],
        'root_cause_message': deepest['message'],
        'failing_operation': str(failing_operation),
        'paths': paths,
        'disk': disk,
    }
    if isinstance(exc, OSError) and getattr(exc, 'errno', None) is not None:
        diag['errno'] = int(exc.errno)
        diag['os_error'] = str(getattr(exc, 'strerror', '') or '')
    else:
        # The quota/OS error is often a CAUSE deep in the chain (e.g.
        # DatasetGenerationError from an OSError) — surface it if present.
        cur = getattr(exc, '__cause__', None) or getattr(exc, '__context__', None)
        seen = {id(exc)}
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            if isinstance(cur, OSError) and getattr(cur, 'errno', None) is not None:
                diag['errno'] = int(cur.errno)
                diag['os_error'] = str(getattr(cur, 'strerror', '') or '')
                if getattr(cur, 'filename', None) and str(cur.filename) not in diag['paths']:
                    diag['paths'].insert(0, str(cur.filename))
                break
            cur = getattr(cur, '__cause__', None) or getattr(cur, '__context__', None)
    return diag


def _raise_with_diagnostics(exc, failing_operation, extra_paths=(), message=None):
    err = DatasetError(message if message is not None else (
        '%s: %s' % (type(exc).__name__, str(exc)[:300])))
    err.diagnostics = _build_diagnostics(exc, failing_operation, extra_paths)
    raise err


class DatasetError(ValueError):
    pass


def _caused_by_suffix(exc, limit=320):
    """One-line summary of an exception's __cause__/__context__ chain.

    str(exc) drops chained causes — e.g. DatasetGenerationError("An error
    occurred while generating the dataset") hides the real download, disk,
    or Arrow failure in `from e`. Browser-safe: exception type names plus
    first message lines only, truncated; no tokens, paths kept as-is from
    the library message.
    """
    parts = []
    seen = set()
    cur = getattr(exc, '__cause__', None) or getattr(exc, '__context__', None)
    while cur is not None and id(cur) not in seen and len(parts) < 3:
        seen.add(id(cur))
        first = str(cur).strip().split('\n')[0][:200]
        parts.append('%s: %s' % (type(cur).__name__, first))
        cur = getattr(cur, '__cause__', None) or getattr(cur, '__context__', None)
    if not parts:
        return ''
    return (' (caused by %s)' % ' <- '.join(parts))[:limit]


def sniff_format(filename):
    name = (filename or '').lower()
    if name.endswith('.tsv') or name.endswith('.tab'):
        return 'tsv'
    if name.endswith('.json'):
        return 'json'
    return 'csv'


def load_frame_from_text(filename, content, max_bytes, max_rows):
    raw = content if isinstance(content, str) else str(content or '')
    nbytes = len(raw.encode('utf-8'))
    if nbytes == 0:
        raise DatasetError('Uploaded file is empty.')
    if nbytes > max_bytes:
        raise DatasetError(
            'Dataset too large: %d bytes (limit %d bytes).' % (nbytes, max_bytes))
    fmt = sniff_format(filename)
    try:
        if fmt == 'tsv':
            df = pd.read_csv(io.StringIO(raw), sep='\t')
        elif fmt == 'json':
            df = pd.read_json(io.StringIO(raw))
            if not isinstance(df, pd.DataFrame):
                raise DatasetError('JSON must decode to a table (list of objects).')
        else:
            df = pd.read_csv(io.StringIO(raw))
    except DatasetError:
        raise
    except Exception as e:
        raise DatasetError('Could not parse %s file: %s' % (fmt.upper(), e))
    if df.shape[1] == 0:
        raise DatasetError('Dataset has no columns.')
    truncated = False
    if len(df) > max_rows:
        df = df.iloc[:max_rows].copy()
        truncated = True
    if len(df) == 0:
        raise DatasetError('Dataset has no rows.')
    return df, {'format': fmt, 'bytes': nbytes, 'truncated': truncated}


# ── Bounded Hugging Face ingestion ───────────────────────────────────────
# Streaming is the primary path: at most max_rows examples are pulled from
# the iterable before conversion, so an oversized split is never downloaded.
# A non-streaming fallback exists only when explicitly enabled/configured and
# is logged, marked in the returned metadata, and size-budgeted when a budget
# is configured. It is never a silent unlimited retry.
HF_NON_STREAMING_DEFAULT_MAX_BYTES = 0  # 0 = pre-download budget disabled


def _hf_env_flag(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ('1', 'true', 'yes', 'on')


def _hf_env_int(name, default):
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == '':
        return int(default)
    try:
        return int(str(raw).strip())
    except Exception:
        return int(default)


def _hf_error(message, code, diagnostics=None):
    err = DatasetError(message)
    err.code = code
    if diagnostics is not None:
        err.diagnostics = diagnostics
    return err


def _hf_is_mapping(obj):
    # DatasetDict/IterableDatasetDict (and plain dicts) expose keys/getitem and
    # no to_pandas; a single Dataset/IterableDataset does not.
    return (hasattr(obj, 'keys') and hasattr(obj, '__getitem__')
            and not hasattr(obj, 'to_pandas'))


def _hf_kind(obj):
    # Real datasets classes first: recent IterableDataset versions also expose
    # to_pandas, so attribute checks alone are not reliable.
    try:
        from datasets import (Dataset as _DS, IterableDataset as _IDS,
                             DatasetDict as _DD, IterableDatasetDict as _IDDD)
        if isinstance(obj, _IDDD):
            return 'iterable_dict'
        if isinstance(obj, _IDS):
            return 'iterable_dataset'
        if isinstance(obj, _DD):
            return 'dataset_dict'
        if isinstance(obj, _DS):
            return 'dataset'
    except Exception:
        pass
    if _hf_is_mapping(obj):
        return 'mapping'
    if hasattr(obj, '__iter__') and not hasattr(obj, 'to_pandas'):
        return 'iterable_dataset'
    if hasattr(obj, 'to_pandas'):
        return 'dataset'
    return 'unknown'


def _hf_extract_split(source, split, dataset_id=None):
    """Resolve a split from a Dataset/IterableDataset mapping, or pass through
    a single dataset/iterable. Never calls to_pandas on a mapping."""
    if _hf_is_mapping(source):
        keys = list(source.keys())
        if not keys:
            raise _hf_error('Hugging Face dataset has no splits.', 'hf_split_not_found')
        if split is not None:
            if split not in keys:
                raise _hf_error(
                    'Split %r not found in %s (have %s).' % (
                        split, dataset_id or '?', keys),
                    'hf_split_not_found')
            return split, source[split]
        pick = 'train' if 'train' in keys else keys[0]
        return pick, source[pick]
    return (split if split is not None else 'auto'), source


def _hf_read_bounded(source, max_rows):
    """Consume at most max_rows examples (plus one probe row to detect
    truncation). Returns the retained rows and whether more existed."""
    it = iter(source)
    rows = []
    truncated = False
    for i, row in enumerate(it):
        if i >= max_rows:
            truncated = True
            break
        rows.append(row)
    return rows, truncated


def _hf_flatten_tabular(df):
    # Flatten list/struct/array columns to JSON strings so the frame stays
    # tabular. Shared by streaming and non-streaming paths.
    for c in list(df.columns):
        if not len(df):
            break
        v0 = df[c].iloc[0]
        if isinstance(v0, np.ndarray):
            df[c] = df[c].map(lambda v: json.dumps(
                v.tolist() if isinstance(v, np.ndarray) else v, default=str))
        elif isinstance(v0, (list, dict)):
            df[c] = df[c].map(lambda v: json.dumps(v, default=str))
    return df


def _hf_rows_to_frame(rows, features):
    df = None
    if rows and features is not None:
        # Prefer the original Arrow feature schema so dtypes are preserved
        # where the datasets library supports round-tripping the rows.
        try:
            from datasets import Dataset as _DS
            df = _DS.from_list(rows, features=features).to_pandas()
        except Exception:
            df = None
    if df is None:
        df = pd.DataFrame(rows)
    if features is not None:
        try:
            cols = list(features.keys())
            for c in cols:
                if c not in df.columns:
                    df[c] = None
            df = df[cols]
        except Exception:
            pass
    if not len(df) and features is not None:
        # Preserve column names (and dtypes when possible) for an empty split.
        try:
            from datasets import Dataset as _DS
            df = _DS.from_dict({c: [] for c in features.keys()},
                               features=features).to_pandas()
        except Exception:
            df = pd.DataFrame({c: pd.Series(dtype=object) for c in features.keys()})
    return _hf_flatten_tabular(df)


def _hf_dataframe_from_source(source, failing_operation='ds.to_pandas'):
    try:
        return source.to_pandas() if hasattr(source, 'to_pandas') else pd.DataFrame(source)
    except Exception as e:
        err = _hf_error('Could not convert dataset to table: %s' % e, 'hf_conversion_error')
        err.diagnostics = _build_diagnostics(e, failing_operation)
        raise err


def _hf_repo_size_bytes(dataset_id, config=None):
    """Best-effort repo size for the optional non-streaming budget. Returns
    None when the size cannot be determined (offline, script-based, etc.)."""
    try:
        from huggingface_hub import HfApi
        info = HfApi().dataset_info(dataset_id, files_metadata=True)
        total, found = 0, False
        for sib in getattr(info, 'siblings', None) or []:
            size = getattr(sib, 'size', None)
            if size:
                total += int(size)
                found = True
        return total if found else None
    except Exception:
        return None


def _hf_human_bytes(n):
    n = int(n)
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if n < 1024 or unit == 'TB':
            return '%d %s' % (n, unit) if unit == 'B' else '%.1f %s' % (n, unit)
        n /= 1024.0


def _hf_is_definitive_error(exc):
    """True for failures a non-streaming retry cannot fix (missing dataset/
    config/split, gating, rate limit). Skipping the fallback avoids an
    unnecessary full download after an unavoidable 404/auth/split error."""
    low = ('%s: %s' % (type(exc).__name__, exc)).lower()
    markers = (
        "doesn't exist", "couldn't find", 'not found', ' 404', '(404',
        'filenotfound', 'builderconfig', 'bad split', 'available splits',
        'unknown split', 'should be one of', 'gated', 'must be authenticated',
        ' 401', '(401', ' 403', '(403', 'forbidden', 'too many requests', '429',
    )
    return any(m in low for m in markers)


def _hf_non_streaming_fallback(load_dataset, path, name, split, max_rows, emit, ctx, cause):
    emit('fallback_non_streaming', reason=type(cause).__name__, streaming=False)
    size = None
    if ctx['max_bytes']:
        size = _hf_repo_size_bytes(path, name)
        if size is not None and size > ctx['max_bytes']:
            raise _hf_error(
                'Hugging Face dataset %r is about %s bytes, exceeding '
                'HF_NON_STREAMING_MAX_BYTES=%s; refusing an unbounded '
                'non-streaming download. Use a streaming-compatible dataset '
                'or raise the explicit budget.' %
                (path, _hf_human_bytes(size), ctx['max_bytes']),
                'hf_streaming_unsupported')
    if size is None:
        emit('fallback_size_unknown', max_bytes=ctx['max_bytes'] or None)
    try:
        full = load_dataset(path, name, split=split, streaming=False)
        used_split, source = _hf_extract_split(full, split)
    except Exception as e:
        if split is not None:
            # Explicit fallback: retry the whole dataset once and pick the
            # split, rather than failing on a transient split-load error.
            try:
                full_all = load_dataset(path, name, split=None, streaming=False)
                used_split, source = _hf_extract_split(full_all, split)
            except Exception as e2:
                raise _hf_error(
                    'Could not load Hugging Face dataset %r (split %r) via the '
                    'non-streaming fallback: %s%s'
                    % (path, split, e2, _caused_by_suffix(e2)),
                    'hf_streaming_unsupported') from e2
        else:
            raise _hf_error(
                'Could not load Hugging Face dataset %r: %s%s'
                % (path, e, _caused_by_suffix(e)), 'ingest_error') from e
    df = _hf_dataframe_from_source(source)
    _hf_flatten_tabular(df)
    truncated = len(df) > max_rows
    if truncated:
        df = df.iloc[:max_rows].copy()
    info = {
        'split': used_split,
        'truncated': truncated,
        'mode': 'non-streaming-fallback',
        'fallback': True,
        'rows_read': int(len(df)),
        'max_rows': int(max_rows),
        'source_kind': _hf_kind(source),
        'size_check': 'known' if size is not None else ('disabled' if not ctx['max_bytes'] else 'unknown'),
    }
    emit('fallback_loaded', split=used_split, rows=int(len(df)), truncated=truncated)
    return df, info


def _hf_final_error(path, split, primary, fallback_exc=None, max_rows=None,
                   streaming_unsupported=False, print_traceback=True):
    if streaming_unsupported:
        where = ' (split %r)' % split if split is not None else ''
        msg = ('Streaming is not available for Hugging Face dataset %r%s. '
               'Enable HF_NON_STREAMING_FALLBACK=1 to allow an explicit '
               'non-streaming fallback%s.'
               % (path, where,
                  (' bounded to %d rows.' % max_rows) if max_rows else ''))
        err = _hf_error(msg, 'hf_streaming_unsupported')
        err.diagnostics = _build_diagnostics(primary, 'load_dataset')
        if print_traceback:
            traceback.print_exception(type(primary), primary, primary.__traceback__)
        return err
    msg = 'Could not load Hugging Face dataset %r%s: %s%s' % (
        path, (' (split %r)' % split) if split is not None else '',
        primary, _caused_by_suffix(primary))
    if fallback_exc is not None:
        msg += ' Non-streaming fallback also failed: %s%s.' % (
            fallback_exc, _caused_by_suffix(fallback_exc))
    err = DatasetError(msg)
    err.diagnostics = _build_diagnostics(primary, 'load_dataset')
    if print_traceback:
        traceback.print_exception(type(primary), primary, primary.__traceback__)
    return err


def _hf_convert_source(source, split, max_rows, emit, mode, fallback):
    kind = _hf_kind(source)
    emit('converting', source_kind=kind, split=split)
    if kind == 'iterable_dataset':
        rows, truncated = _hf_read_bounded(source, max_rows)
        emit('reading_rows', rows=len(rows), truncated=truncated, max_rows=max_rows)
        try:
            df = _hf_rows_to_frame(rows, getattr(source, 'features', None))
        except Exception as e:
            err = _hf_error('Could not convert dataset to table: %s' % e, 'hf_conversion_error')
            err.diagnostics = _build_diagnostics(e, 'ds.to_pandas')
            raise err
        info = {
            'split': split, 'truncated': truncated, 'mode': mode,
            'fallback': fallback, 'rows_read': int(len(df)),
            'max_rows': int(max_rows), 'source_kind': kind,
        }
        return df, info
    if kind == 'dataset':
        df = _hf_dataframe_from_source(source)
        _hf_flatten_tabular(df)
        truncated = len(df) > max_rows
        if truncated:
            df = df.iloc[:max_rows].copy()
        info = {
            'split': split, 'truncated': truncated, 'mode': mode,
            'fallback': fallback, 'rows_read': int(len(df)),
            'max_rows': int(max_rows), 'source_kind': kind,
        }
        return df, info
    if kind == 'mapping':
        used, src = _hf_extract_split(source, split)
        return _hf_convert_source(src, used, max_rows, emit, mode, fallback)
    raise _hf_error(
        'Unable to read Hugging Face split %r (unrecognized dataset object of type %s).'
        % (split, type(source).__name__), 'hf_conversion_error')


def load_frame_from_hf(dataset_id, split=None, max_rows=50000, config=None, progress=None):
    """Load a bounded Hugging Face table.

    Primary path uses streaming=True and reads at most max_rows examples before
    converting to pandas, so oversized splits are not downloaded. When no
    split is given, available splits are resolved from a lazy streaming mapping
    and train (or the first split) is selected. A non-streaming fallback is
    explicit (HF_NON_STREAMING_FALLBACK), logged, marked in the metadata, and
    size-budgeted when HF_NON_STREAMING_MAX_BYTES is configured.
    """
    try:
        from datasets import load_dataset
    except Exception as e:
        raise DatasetError('Hugging Face datasets library unavailable: %s' % e)
    if not dataset_id or not isinstance(dataset_id, str):
        raise DatasetError('dataset_id is required.')
    if config is not None and (not isinstance(config, str) or not config.strip()):
        raise DatasetError('Invalid dataset configuration.')
    name = config.strip() if isinstance(config, str) and config.strip() else None
    try:
        max_rows = int(max_rows)
    except Exception:
        raise DatasetError('max_rows must be an integer.')
    if max_rows < 1:
        raise DatasetError('max_rows must be a positive integer.')
    path = dataset_id.strip()

    def emit(stage, **kw):
        if progress is not None:
            try:
                progress(stage, **kw)
            except Exception:
                pass

    ctx = {
        'enabled': _hf_env_flag('HF_NON_STREAMING_FALLBACK', True),
        'max_bytes': _hf_env_int('HF_NON_STREAMING_MAX_BYTES',
                                HF_NON_STREAMING_DEFAULT_MAX_BYTES),
    }

    def fail(primary, fallback_exc=None, streaming_unsupported=False):
        err = _hf_final_error(path, split, primary, fallback_exc, max_rows,
                             streaming_unsupported=streaming_unsupported)
        raise err

    if split is not None:
        try:
            source = load_dataset(path, name, split=split, streaming=True)
            emit('loading_split', split=split, streaming=True)
            return _hf_convert_source(source, split, max_rows, emit,
                                      mode='streaming', fallback=False)
        except Exception as e:
            first = e
            emit('split_load_failed', split=split, error_type=type(e).__name__)
            # Recovery via a lazy no-split streaming mapping: resolves the split
            # without downloading the full dataset (or any other split).
            try:
                all_source = load_dataset(path, name, split=None, streaming=True)
                used_split, source = _hf_extract_split(all_source, split, path)
                emit('split_recovered', split=used_split)
                return _hf_convert_source(source, used_split, max_rows, emit,
                                          mode='streaming', fallback='split-recovery')
            except Exception as resolve_exc:
                if getattr(resolve_exc, 'code', None) == 'hf_split_not_found':
                    raise resolve_exc
            fallback_exc = None
            if ctx['enabled'] and not _hf_is_definitive_error(first):
                try:
                    return _hf_non_streaming_fallback(load_dataset, path, name, split, max_rows,
                                                      emit, ctx, first)
                except Exception as fb_exc:
                    fallback_exc = fb_exc
                    if getattr(fb_exc, 'code', None) == 'hf_streaming_unsupported' \
                            and 'exceeding' in str(fb_exc):
                        raise fb_exc
            raise fail(first, fallback_exc,
                       streaming_unsupported=not ctx['enabled'] and not _hf_is_definitive_error(first))
    # No split: resolve from a lazy streaming mapping, preferring train.
    try:
        all_source = load_dataset(path, name, split=None, streaming=True)
        used_split, source = _hf_extract_split(all_source, None)
        emit('split_resolved', split=used_split, streaming=True)
        emit('loading_split', split=used_split, streaming=True)
        return _hf_convert_source(source, used_split, max_rows, emit,
                                  mode='streaming', fallback=False)
    except Exception as e:
        first = e
        emit('split_load_failed', error_type=type(e).__name__)
        if getattr(first, 'code', None) == 'hf_split_not_found':
            raise first
        fallback_exc = None
        if ctx['enabled'] and not _hf_is_definitive_error(first):
            try:
                return _hf_non_streaming_fallback(load_dataset, path, name, None, max_rows,
                                                  emit, ctx, first)
            except Exception as fb_exc:
                fallback_exc = fb_exc
                if getattr(fb_exc, 'code', None) == 'hf_streaming_unsupported' \
                        and 'exceeding' in str(fb_exc):
                    raise fb_exc
        raise fail(first, fallback_exc,
                   streaming_unsupported=not ctx['enabled'] and not _hf_is_definitive_error(first))


def _kind_of(series):
    if pd.api.types.is_bool_dtype(series):
        return 'boolean'
    if pd.api.types.is_datetime64_any_dtype(series):
        return 'datetime'
    if pd.api.types.is_numeric_dtype(series):
        return 'numeric'
    return 'categorical'


def column_metadata(df, max_categories=50):
    meta = []
    for name in df.columns:
        s = df[name]
        kind = _kind_of(s)
        m = {
            'name': str(name),
            'dtype': str(s.dtype),
            'kind': kind,
            'missing': int(s.isna().sum()),
            'unique': int(s.nunique(dropna=True)),
        }
        if kind == 'numeric':
            d = s.dropna()
            if len(d):
                m.update({
                    'min': float(d.min()), 'max': float(d.max()),
                    'mean': float(d.mean()), 'std': float(d.std()) if len(d) > 1 else 0.0,
                })
        else:
            top = s.value_counts(dropna=True).head(max_categories)
            m['top_values'] = [{'value': str(v), 'count': int(c)} for v, c in top.items()]
        meta.append(m)
    return meta


def profile_dataframe(df, target=None, hist_bins=20, max_corr_cols=30,
                      scatter_cap=500):
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    num_cols = [c for c in df.columns if _kind_of(df[c]) == 'numeric']
    cat_cols = [c for c in df.columns if _kind_of(df[c]) in ('categorical', 'boolean')]
    profile = {
        'row_count': n_rows,
        'column_count': n_cols,
        'columns': [str(c) for c in df.columns],
        'column_metadata': column_metadata(df),
        'duplicate_rows': int(df.duplicated().sum()),
        'numeric_columns': [str(c) for c in num_cols],
        'categorical_columns': [str(c) for c in cat_cols],
        'numeric_summary': {},
        'categorical_summary': {},
        'target_distribution': None,
        'correlation': None,
        'boxplot': {},
        'scatter': None,
        'preview': df.head(MAX_PREVIEW_ROWS).astype(str).to_dict(orient='records'),
    }
    for c in num_cols:
        s = pd.to_numeric(df[c], errors='coerce').dropna()
        if not len(s):
            continue
        q = s.quantile([0, 0.25, 0.5, 0.75, 1.0])
        counts, edges = _histogram(s, hist_bins)
        profile['numeric_summary'][str(c)] = {
            'count': int(len(s)), 'mean': float(s.mean()),
            'std': float(s.std()) if len(s) > 1 else 0.0,
            'min': float(q.iloc[0]), 'q1': float(q.iloc[1]),
            'median': float(q.iloc[2]), 'q3': float(q.iloc[3]),
            'max': float(q.iloc[4]),
            'histogram': {'bins': edges, 'counts': counts},
        }
        profile['boxplot'][str(c)] = {
            'min': float(q.iloc[0]), 'q1': float(q.iloc[1]),
            'median': float(q.iloc[2]), 'q3': float(q.iloc[3]),
            'max': float(q.iloc[4]),
        }
    for c in cat_cols:
        vc = df[c].value_counts(dropna=False).head(20)
        profile['categorical_summary'][str(c)] = {
            'unique': int(df[c].nunique(dropna=True)),
            'missing': int(df[c].isna().sum()),
            'values': [{'value': (None if pd.isna(v) else str(v)), 'count': int(n)}
                        for v, n in vc.items()],
        }
    if target is not None and target in df.columns:
        vc = df[target].value_counts(dropna=False)
        profile['target_distribution'] = {
            'column': str(target),
            'values': [{'value': (None if pd.isna(v) else str(v)), 'count': int(n)}
                       for v, n in vc.items()],
        }
    use = num_cols[:max_corr_cols]
    if len(use) >= 2:
        try:
            corr = df[use].apply(pd.to_numeric, errors='coerce').corr(numeric_only=True)
            profile['correlation'] = {
                'columns': [str(c) for c in corr.columns],
                'matrix': [[(None if pd.isna(v) else round(float(v), 3)) for v in row]
                           for row in corr.values.tolist()],
            }
        except Exception:
            profile['correlation'] = None
    if len(num_cols) >= 2:
        a, b = num_cols[0], num_cols[1]
        sub = df[[a, b]].dropna().head(scatter_cap)
        try:
            profile['scatter'] = {
                'x': str(a), 'y': str(b),
                'points': [[float(x), float(y)] for x, y in
                    zip(pd.to_numeric(sub[a], errors='coerce'),
                        pd.to_numeric(sub[b], errors='coerce'))],
            }
        except Exception:
            profile['scatter'] = None
    return profile


def _histogram(s, bins):
    try:
        counts, edges = __import__('numpy').histogram(s.values, bins=bins)
        return [int(c) for c in counts], [float(e) for e in edges]
    except Exception:
        return [], []


def apply_view(df, view):
    """Apply drop_columns / filters / sampling. Returns (frame, applied)."""
    view = view or {}
    applied = {'dropped': [], 'filters': [], 'sampled': None}
    out = df
    drop = [c for c in (view.get('drop_columns') or []) if c in out.columns]
    if drop:
        out = out.drop(columns=drop)
        applied['dropped'] = [str(c) for c in drop]
    for f in (view.get('filters') or []):
        col, op, val = f.get('column'), f.get('op'), f.get('value')
        if col not in out.columns or op not in ('==', '!=', '>', '>=', '<', '<=',
                                                'contains', 'not_null', 'is_null'):
            continue
        s = out[col]
        try:
            if op == '==':
                mask = s.astype(str) == str(val)
            elif op == '!=':
                mask = s.astype(str) != str(val)
            elif op in ('>', '>=', '<', '<='):
                num, v = pd.to_numeric(s, errors='coerce'), float(val)
                mask = num > v if op == '>' else (num >= v if op == '>=' else
                      (num < v if op == '<' else num <= v))
                mask = mask.fillna(False)
            elif op == 'contains':
                mask = s.astype(str).str.contains(str(val), na=False)
            elif op == 'not_null':
                mask = s.notna()
            else:
                mask = s.isna()
        except (ValueError, TypeError):
            continue
        out = out[mask]
        applied['filters'].append({'column': str(col), 'op': op, 'value': val})
    sample = view.get('sample') or {}
    n, frac = sample.get('n'), sample.get('frac')
    try:
        if n and int(n) > 0 and int(n) < len(out):
            out = out.sample(n=int(n), random_state=int(sample.get('seed', 42)))
            applied['sampled'] = {'n': int(n)}
        elif frac and 0 < float(frac) < 1:
            out = out.sample(frac=float(frac), random_state=int(sample.get('seed', 42)))
            applied['sampled'] = {'frac': float(frac)}
    except (ValueError, TypeError):
        pass
    return out.copy(), applied


def dataset_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def workspace_paths(base_dir, ws_id):
    root = os.path.join(base_dir, 'ml_workspaces', ws_id)
    return {
        'root': root,
        'data': os.path.join(root, 'data.csv'),
        'profile': os.path.join(root, 'profile.json'),
        'manifest': os.path.join(root, 'manifest.json'),
    }


def save_workspace(base_dir, ws_id, df, manifest):
    p = workspace_paths(base_dir, ws_id)
    try:
        os.makedirs(p['root'], exist_ok=True)
    except Exception as e:
        _raise_with_diagnostics(
            e, 'save_workspace:create workspace dir',
            extra_paths=[p['root']],
            message='Could not create dataset workspace: %s' % e)
    try:
        df.to_csv(p['data'], index=False)
    except Exception as e:
        # Disk-quota (Errno 122) and similar write failures surface here:
        # carry structured diagnostics so the root cause is observable.
        _raise_with_diagnostics(
            e, 'save_workspace:write data.csv',
            extra_paths=[p['data'], p['root']],
            message='Could not save dataset to workspace: %s' % e)
    manifest = dict(manifest)
    manifest['sha256'] = dataset_sha256(p['data'])
    with open(p['manifest'], 'w') as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_workspace_frame(base_dir, ws_id):
    p = workspace_paths(base_dir, ws_id)
    if not os.path.exists(p['data']):
        raise DatasetError('Dataset workspace %r has no data file.' % ws_id)
    return pd.read_csv(p['data'])


def load_manifest(base_dir, ws_id):
    p = workspace_paths(base_dir, ws_id)
    if not os.path.exists(p['manifest']):
        raise DatasetError('Unknown dataset workspace: %s' % ws_id)
    with open(p['manifest']) as f:
        return json.load(f)