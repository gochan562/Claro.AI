"""Sklearn Pipeline / ColumnTransformer construction.

CRITICAL INVARIANT (enforced by experiment_runner, unit-tested here):
preprocessors are FIT ONLY on training data. This module only BUILDS the
(unfitted) transformer from a serializable config; fitting happens on the
train split inside a Pipeline. Never call fit on full/test data.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

import re

import numpy as np


class PreprocessingError(ValueError):
    pass


NUM_IMPUTE = ('median', 'mean', 'most_frequent', 'constant')
CAT_IMPUTE = ('most_frequent', 'constant')
NUM_SCALER = ('none', 'standard', 'minmax')
CAT_ENCODER = ('onehot', 'ordinal')


def validate_preprocessing_config(cfg, numeric_cols, categorical_cols):
    cfg = cfg or {}
    num_cols = [c for c in numeric_cols]
    cat_cols = [c for c in categorical_cols]
    num = cfg.get('numeric') or {}
    cat = cfg.get('categorical') or {}
    n_imp = num.get('impute', 'median')
    if n_imp not in NUM_IMPUTE:
        raise PreprocessingError('Unknown numeric imputation: %r.' % (n_imp,))
    n_scaler = num.get('scaler', 'standard')
    if n_scaler not in NUM_SCALER:
        raise PreprocessingError('Unknown numeric scaler: %r.' % (n_scaler,))
    c_imp = cat.get('impute', 'most_frequent')
    if c_imp not in CAT_IMPUTE:
        raise PreprocessingError('Unknown categorical imputation: %r.' % (c_imp,))
    c_enc = cat.get('encoder', 'onehot')
    if c_enc not in CAT_ENCODER:
        raise PreprocessingError('Unknown categorical encoder: %r.' % (c_enc,))
    for key in ('numeric_columns', 'categorical_columns'):
        vals = cfg.get(key) or []
        if not isinstance(vals, list) or any(not isinstance(v, str) for v in vals):
            raise PreprocessingError('%s must be a list of column names.' % key)
    for c in (cfg.get('numeric_columns') or []):
        if c not in num_cols:
            raise PreprocessingError('Numeric column %r is not numeric.' % c)
    for c in (cfg.get('categorical_columns') or []):
        if c not in cat_cols:
            raise PreprocessingError('Categorical column %r is not categorical.' % c)
    log_cols = [c for c in (num.get('log_columns') or []) if c in num_cols]
    return {
        'numeric_columns': list(cfg.get('numeric_columns') or num_cols),
        'categorical_columns': list(cfg.get('categorical_columns') or cat_cols),
        'numeric': {
            'impute': n_imp,
            'impute_value': num.get('impute_value', 0),
            'scaler': n_scaler,
            'log_columns': log_cols,
        },
        'categorical': {'impute': c_imp, 'impute_value': cat.get('impute_value', 'missing'),
                        'encoder': c_enc,
                        'sparse_output': bool(cat.get('sparse_output') or cfg.get('sparse_output'))},
    }


def _numeric_steps(spec):
    steps = [('impute', SimpleImputer(strategy=spec['impute'],
                                      fill_value=spec['impute_value']))]
    if spec['scaler'] == 'standard':
        steps.append(('scaler', StandardScaler()))
    elif spec['scaler'] == 'minmax':
        steps.append(('scaler', MinMaxScaler()))
    return steps


def build_preprocessor(cfg, numeric_cols, categorical_cols, sparse_output=None):
    """Build an UNFITTED ColumnTransformer (or None when nothing to do).

    sparse_output=None honours the config; the runner passes an explicit value
    so the encoder is only sparse when the selected estimator supports it.
    """
    spec = validate_preprocessing_config(cfg, numeric_cols, categorical_cols)
    transformers = []
    num_cols = [c for c in spec['numeric_columns'] if c in numeric_cols]
    cat_cols = [c for c in spec['categorical_columns'] if c in categorical_cols]
    log_cols = [c for c in spec['numeric'].get('log_columns', []) if c in num_cols]
    num_main = [c for c in num_cols if c not in log_cols]
    if num_main:
        transformers.append(('num', Pipeline(_numeric_steps(spec['numeric'])), num_main))
    if log_cols:
        # log1p branch on raw values (impute first so NaNs do not poison
        # the log); kept separate so the main numeric scaler is untouched.
        log_steps = [('impute', SimpleImputer(strategy=spec['numeric']['impute'],
                                              fill_value=spec['numeric']['impute_value'])),
                     ('log', FunctionTransformer(np.log1p, validate=False))]
        if spec['numeric']['scaler'] == 'standard':
            log_steps.append(('scaler', StandardScaler()))
        elif spec['numeric']['scaler'] == 'minmax':
            log_steps.append(('scaler', MinMaxScaler()))
        transformers.append(('log', Pipeline(log_steps), log_cols))
    if cat_cols:
        if spec['categorical']['encoder'] == 'onehot':
            sparse = (spec['categorical'].get('sparse_output') if sparse_output is None
                      else bool(sparse_output))
            enc = OneHotEncoder(handle_unknown='ignore', sparse_output=sparse)
        else:
            enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        transformers.append(('cat', Pipeline([
            ('impute', SimpleImputer(strategy=spec['categorical']['impute'],
                                     fill_value=spec['categorical']['impute_value'])),
            ('encode', enc),
        ]), cat_cols))
    if not transformers:
        return None, spec
    ct = ColumnTransformer(transformers, remainder='drop', verbose_feature_names_out=False)
    return ct, spec


def summarize_preprocessor(spec):
    """Human-readable pipeline summary for the UI."""
    lines = []
    if spec['numeric_columns']:
        n = spec['numeric']
        lines.append('numeric [%s]: impute=%s, scaler=%s%s' % (
            ', '.join(spec['numeric_columns']), n['impute'], n['scaler'],
            (', log(%s)' % ', '.join(n['log_columns'])) if n['log_columns'] else ''))
    if spec['categorical_columns']:
        c = spec['categorical']
        lines.append('categorical [%s]: impute=%s, encoder=%s' % (
            ', '.join(spec['categorical_columns']), c['impute'], c['encoder']))
    if not lines:
        return 'passthrough (no transformations)'
    return '; '.join(lines)


def fitted_feature_names(preprocessor, input_columns):
    """Output feature names after fitting (best effort, never raises)."""
    try:
        names = list(preprocessor.get_feature_names_out())
        return [str(n) for n in names]
    except Exception:
        pass
    try:
        names = []
        for name, trans, cols in preprocessor.transformers_:
            if name == 'remainder' or trans == 'drop':
                continue
            cols = list(cols)
            if name == 'cat':
                enc = trans.named_steps.get('encode')
                if hasattr(enc, 'get_feature_names_out'):
                    try:
                        names.extend(str(n) for n in enc.get_feature_names_out(cols))
                        continue
                    except Exception:
                        pass
            names.extend(str(c) for c in cols)
        return names or list(input_columns)
    except Exception:
        return list(input_columns)


# ── High-cardinality / dense-encoding safety ─────────────────────────────
# Centralized, configurable thresholds. The runner passes an optional
# per-experiment override (cfg['cardinality_safety']); defaults live here so
# there are no scattered magic numbers.

DEFAULT_CARDINALITY_THRESHOLDS = {
    'max_unique_values': 1000,
    'max_cardinality_ratio': 0.9,
    'near_unique_ratio': 0.9,
    'max_dense_bytes': 2 * 1024 ** 3,   # 2 GiB dense one-hot estimate
    'dense_bytes_per_element': 8,       # float64
    'dense_overhead_factor': 1.25,      # allocator/copy overhead
    'min_avg_text_length': 20,
    'text_space_ratio': 0.5,
    'min_unique_for_text': 50,
}


class PreprocessingValidationError(PreprocessingError):
    def __init__(self, message, code='preprocessing_invalid', details=None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


class PreprocessingSafetyError(PreprocessingError):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.code = 'preprocessing_high_cardinality'
        self.details = details or {}


def _fmt_bytes(n):
    n = float(n)
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if n < 1024 or unit == 'TB':
            return ('%d B' % int(n)) if unit == 'B' else ('%.1f %s' % (n, unit))
        n /= 1024.0
    return '%d B' % int(n)


def _merge_cardinality_thresholds(override):
    th = dict(DEFAULT_CARDINALITY_THRESHOLDS)
    if override:
        for k, v in dict(override).items():
            if k not in th:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise PreprocessingValidationError(
                    'cardinality_safety.%s must be a number.' % k, code='preprocessing_invalid')
            if v < 0:
                raise PreprocessingValidationError(
                    'cardinality_safety.%s must be >= 0.' % k, code='preprocessing_invalid')
            th[k] = float(v)
    return th


def _looks_like_url(value):
    s = str(value)
    return bool(re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', s)) or 'www.' in s.lower()


def _looks_like_path(value):
    s = str(value)
    if _looks_like_url(s):
        return False
    if s.startswith(('/', '~', './', '.\\')):
        return True
    if '\\' in s or '/' in s:
        return bool(re.search(r'[\w.\-]+[\\/]', s)) or bool(re.search(r'[\\/][\w.\-]+$', s))
    return bool(re.search(r'\.(csv|tsv|json|parquet|pkl|joblib|npy|png|jpe?g|gif|txt|log|zip|gz)$',
                         s, re.I))


def _onehot_width(series, impute):
    n_unique = int(series.dropna().nunique(dropna=True))
    # Constant imputation adds an explicit "missing" category.
    return n_unique + (1 if impute == 'constant' else 0)


def _assess_categorical_column(name, series, spec, th, sparse_effective=False):
    encoder = spec['categorical']['encoder']
    impute = spec['categorical']['impute']
    values = series.dropna()
    rows = int(len(series))
    n_unique = int(values.nunique(dropna=True))
    ratio = (n_unique / rows) if rows else 0.0
    width = _onehot_width(series, impute) if encoder == 'onehot' else 1
    est_bytes = int(rows * width * th['dense_bytes_per_element'] * th['dense_overhead_factor'])

    strs = values.astype(str)
    if len(strs):
        avg_len = float(strs.str.len().mean())
        space_ratio = float(strs.str.contains(r'\s', regex=True, na=False).mean())
        path_hits = float(strs.map(_looks_like_path).mean())
        url_hits = float(strs.map(_looks_like_url).mean())
    else:
        avg_len = space_ratio = path_hits = url_hits = 0.0

    reasons, suggestions = [], set()

    def add(reason, suggestion):
        if reason not in reasons:
            reasons.append(reason)
        suggestions.add(suggestion)

    if rows > 1 and n_unique == rows:
        add('unique_id', 'Exclude identifier columns from preprocessing/features.')
    if n_unique > 1 and ratio >= th['near_unique_ratio']:
        add('near_unique', 'Exclude the column or aggregate/encode it; almost every row is distinct.')
    if url_hits >= 0.5:
        add('url', 'Exclude URL columns or extract a low-cardinality host/path feature.')
    if path_hits >= 0.5 and n_unique >= 10:
        add('file_path', 'Exclude file-path columns or extract low-cardinality parts (extension/directory).')
    if (avg_len >= th['min_avg_text_length'] and space_ratio >= th['text_space_ratio']
            and n_unique >= th['min_unique_for_text'] and n_unique > 1):
        add('free_text', 'Use a text vectorizer (e.g. TF-IDF) for free-form text instead of one-hot, or exclude it from one-hot encoding.')
    if encoder == 'onehot':
        if n_unique >= th['max_unique_values'] or ratio >= th['max_cardinality_ratio']:
            add('high_cardinality', 'Exclude the column, aggregate it, or choose a different encoding/strategy.')
        if (not sparse_effective) and est_bytes > th['max_dense_bytes']:
            add('memory_limit', 'Exclude the column or use sparse encoding only if the estimator supports it; otherwise reduce rows/features.')

    if encoder == 'onehot':
        blocking = bool(reasons)
    else:
        blocking = bool(set(reasons) & {'unique_id', 'near_unique', 'url', 'file_path', 'free_text'})
    return {
        'column': str(name),
        'rows': rows,
        'unique': n_unique,
        'cardinality_ratio': round(ratio, 6),
        'encoded_width': width,
        'estimated_dense_bytes': est_bytes,
        'encoder': encoder,
        'reasons': reasons,
        'blocking': blocking,
        'suggestions': sorted(suggestions),
        'signals': {
            'avg_length': round(avg_len, 2),
            'space_ratio': round(space_ratio, 4),
            'path_hit_ratio': round(path_hits, 4),
            'url_hit_ratio': round(url_hits, 4),
        },
    }


def find_target_preprocessing_hits(target, cfg):
    if not target:
        return []
    target = str(target)
    cfg = cfg or {}
    hits = []
    if target in set(cfg.get('numeric_columns') or []):
        hits.append('numeric_columns')
    if target in set(cfg.get('categorical_columns') or []):
        hits.append('categorical_columns')
    if target in set((cfg.get('numeric') or {}).get('log_columns') or []):
        hits.append('numeric.log_columns')
    return hits


def validate_preprocessing_target_config(target, cfg):
    """Reject a stale config that feeds the target back into the preprocessor.

    Checks the raw config before column resolution so a target that is not a
    feature still produces a clear leak error (not "not numeric/categorical").
    """
    hits = find_target_preprocessing_hits(target, cfg)
    if hits:
        raise PreprocessingValidationError(
            'Target column %r must not be used as a preprocessing feature (%s). '
            'The target is only the estimator y; remove it from the preprocessing selection.'
            % (target, ', '.join(hits)), code='preprocessing_target_leak',
            details={'target_column': str(target), 'fields': hits})
    return cfg


def validate_preprocessing_target(target, spec):
    """Reject a stale config that feeds the target back into the preprocessor."""
    if not target:
        return spec
    target = str(target)
    hits = []
    if target in set(spec.get('numeric_columns') or []):
        hits.append('numeric_columns')
    if target in set(spec.get('categorical_columns') or []):
        hits.append('categorical_columns')
    if target in set((spec.get('numeric') or {}).get('log_columns') or []):
        hits.append('numeric.log_columns')
    if hits:
        raise PreprocessingValidationError(
            'Target column %r must not be used as a preprocessing feature (%s). '
            'The target is only the estimator y; remove it from the preprocessing selection.'
            % (target, ', '.join(hits)), code='preprocessing_target_leak',
            details={'target_column': target, 'fields': hits})
    return spec


def check_cardinality_safety(X, categorical_columns, spec, thresholds=None,
                            numeric_columns=None, sparse_effective=False):
    """Inspect training-split categorical columns before fitting.

    Returns an audit dict, or raises PreprocessingSafetyError listing the
    responsible columns, estimated dense memory, and actionable suggestions.
    Never drops columns silently.
    """
    th = _merge_cardinality_thresholds(thresholds)
    cols = [c for c in (categorical_columns or []) if c in getattr(X, 'columns', [])]
    if not cols:
        return {'checked': 0, 'columns': [], 'estimated_dense_bytes': 0,
                'estimated_dense_width': 0, 'rows': int(len(X)),
                'sparse_effective': bool(sparse_effective), 'thresholds': th}
    encoder = spec['categorical']['encoder']
    numeric_columns = list(numeric_columns or [])
    assessments = [_assess_categorical_column(c, X[c], spec, th, sparse_effective) for c in cols]
    width = len(numeric_columns)
    for a in assessments:
        width += a['encoded_width'] if encoder == 'onehot' else 1
    rows = int(len(X))
    total_dense_bytes = int(rows * width * th['dense_bytes_per_element'] * th['dense_overhead_factor'])
    blocking = [a for a in assessments if a['blocking']]
    if (not sparse_effective) and encoder == 'onehot' and total_dense_bytes > th['max_dense_bytes']:
        widest = max(assessments, key=lambda a: a['estimated_dense_bytes'], default=None)
        entry = dict(widest) if widest else {
            'column': '(matrix)', 'rows': rows, 'unique': 0, 'cardinality_ratio': 0.0,
            'encoded_width': width, 'estimated_dense_bytes': total_dense_bytes,
            'encoder': encoder, 'reasons': [], 'blocking': True, 'suggestions': [],
            'signals': {},
        }
        entry = dict(entry)
        entry['reasons'] = list(entry.get('reasons') or []) + ['memory_limit']
        entry['suggestions'] = sorted(set(entry.get('suggestions') or []) | {
            'Exclude the column or use sparse encoding only if the estimator supports it; otherwise reduce rows/features.'})
        entry['blocking'] = True
        blocking.append(entry)
    details = {
        'checked': len(cols),
        'columns': assessments,
        'blocking_columns': blocking,
        'estimated_dense_bytes': total_dense_bytes,
        'estimated_dense_width': width,
        'rows': rows,
        'sparse_effective': bool(sparse_effective),
        'thresholds': th,
        'max_dense_bytes': th['max_dense_bytes'],
    }
    if blocking:
        parts = []
        for a in blocking[:10]:
            parts.append('%s (%d/%d unique, ratio %.2f, ~%s dense%s; %s; suggest: %s)' % (
                a['column'], a['unique'], a['rows'], a['cardinality_ratio'],
                _fmt_bytes(a['estimated_dense_bytes']),
                ', one-hot' if a['encoder'] == 'onehot' else '',
                ', '.join(a['reasons']) or 'unsafe',
                '; '.join(a['suggestions']) or 'exclude or change encoding'))
        extra = '' if len(blocking) <= 10 else ' (+%d more)' % (len(blocking) - 10)
        raise PreprocessingSafetyError(
            'Preprocessing rejected: %d categorical column(s) are unsafe for this encoding. %s%s '
            'Estimated dense matrix: %d rows x %d columns (~%s), limit ~%s. '
            'Suggestions: exclude identifier/path/URL columns; use a text vectorizer (TF-IDF) for free-form text; '
            'or choose a different encoding strategy/aggregation. Do not ignore this to force-fit.'
            % (len(blocking), ' '.join(parts), extra, rows, width,
               _fmt_bytes(total_dense_bytes), _fmt_bytes(th['max_dense_bytes'])),
            details)
    return details
