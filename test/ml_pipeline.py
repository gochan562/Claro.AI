"""Backend unit tests for the classical-ML pipeline (no server, no network).

Covers: dataset parsing, schema detection, target validation, preprocessing
(fit-on-train-only), split correctness, stratification, seed reproducibility,
classification + regression training, metric validity, prediction, artifact
creation, experiment serialization/reload, CV, and search limits.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml import dataset_manager as dm
from ml import evaluation as ev
from ml import models as mm
from ml import preprocessing as pp
from ml import serialization as se
from ml import split as sp
from ml.experiment_runner import (
    _evaluate_split,
    _expand_search_space,
    _fit_pipeline,
)


def make_frame(n=200, seed=0, missing=True):
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        'age': rng.randint(18, 70, n).astype(float),
        'income': rng.normal(50000, 15000, n),
        'city': rng.choice(['a', 'b', 'c'], n),
        'member': rng.choice(['yes', 'no'], n),
    })
    df['bought'] = ((df['income'] > 52000) ^ (df['city'] == 'a')).astype(int).astype(str)
    df['spend'] = df['income'] * 0.1 + rng.normal(0, 500, n)
    if missing:
        df.loc[::17, 'age'] = np.nan
        df.loc[::23, 'city'] = None
    return df


class DatasetTest(unittest.TestCase):
    def test_csv_tsv_json_parse(self):
        df, _ = dm.load_frame_from_text('a.csv', 'x,y\n1,2\n3,4\n', 10**6, 10**5)
        self.assertEqual(list(df.columns), ['x', 'y'])
        df, _ = dm.load_frame_from_text('a.tsv', 'x\ty\n1\t2\n', 10**6, 10**5)
        self.assertEqual(df.iloc[0]['y'], 2)
        df, _ = dm.load_frame_from_text('a.json', '[{"x": 1}, {"x": 2}]', 10**6, 10**5)
        self.assertEqual(len(df), 2)

    def test_parse_errors(self):
        with self.assertRaises(dm.DatasetError):
            dm.load_frame_from_text('a.csv', '', 10**6, 10**5)
        with self.assertRaises(dm.DatasetError):
            dm.load_frame_from_text('a.csv', 'x\n', 10**6, 10**5)  # header only, no rows
        with self.assertRaises(dm.DatasetError):
            dm.load_frame_from_text('a.json', 'not json{{{', 10**6, 10**5)
        big = 'x\n' + '1\n' * 10
        with self.assertRaises(dm.DatasetError):
            dm.load_frame_from_text('a.csv', big, 5, 10**5)

    def test_row_cap_and_truncation_flag(self):
        df, info = dm.load_frame_from_text('a.csv', 'x\n' + '1\n' * 10, 10**6, 4)
        self.assertEqual(len(df), 4)
        self.assertTrue(info['truncated'])

    def test_schema_detection(self):
        df = make_frame()
        kinds = {m['name']: m['kind'] for m in dm.column_metadata(df)}
        self.assertEqual(kinds['age'], 'numeric')
        self.assertEqual(kinds['city'], 'categorical')
        self.assertEqual(kinds['spend'], 'numeric')
        meta = {m['name']: m for m in dm.column_metadata(df)}
        self.assertGreater(meta['age']['missing'], 0)
        self.assertEqual(meta['city']['unique'], 3)

    def test_profile_shape(self):
        df = make_frame()
        p = dm.profile_dataframe(df, target='bought')
        self.assertEqual(p['row_count'], 200)
        self.assertEqual(p['duplicate_rows'], df.duplicated().sum())
        self.assertIn('age', p['numeric_summary'])
        self.assertIn('histogram', p['numeric_summary']['age'])
        self.assertIsNotNone(p['correlation'])
        self.assertIsNotNone(p['scatter'])
        self.assertIsNotNone(p['target_distribution'])
        self.assertTrue(len(p['preview']) <= 100)

    def test_view_drop_filter_sample(self):
        df = make_frame()
        out, applied = dm.apply_view(df, {'drop_columns': ['member'],
                                          'filters': [{'column': 'city', 'op': '==', 'value': 'a'}],
                                          'sample': {'n': 10, 'seed': 1}})
        self.assertNotIn('member', out.columns)
        self.assertTrue((out['city'] == 'a').all())
        self.assertEqual(len(out), 10)
        self.assertEqual(applied['dropped'], ['member'])


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.df = make_frame().reset_index(drop=True)

    def test_counts_and_coverage(self):
        parts, _ = sp.make_splits(self.df, {'strategy': 'train_val_test', 'train_frac': 0.7,
                                            'val_frac': 0.15, 'test_frac': 0.15, 'seed': 42,
                                            'shuffle': True, 'stratify': False}, target='bought')
        total = sum(len(v) for v in parts.values())
        self.assertEqual(total, len(self.df))
        all_idx = np.concatenate([np.asarray(parts[k]) for k in parts])
        self.assertEqual(len(set(all_idx.tolist())), len(self.df))

    def test_stratification_preserves_ratio(self):
        parts, notes = sp.make_splits(self.df, {'strategy': 'train_val_test', 'train_frac': 0.7,
                                                'val_frac': 0.15, 'test_frac': 0.15, 'seed': 7,
                                                'shuffle': True, 'stratify': True}, target='bought')
        self.assertIn('stratified', notes)
        overall = (self.df['bought'] == 'True').mean()
        for k in ('train', 'validation', 'test'):
            r = (self.df.iloc[np.asarray(parts[k])]['bought'] == 'True').mean()
            self.assertAlmostEqual(r, overall, delta=0.15)

    def test_seed_reproducibility(self):
        cfg = {'strategy': 'train_test', 'train_frac': 0.8, 'test_frac': 0.2,
               'seed': 123, 'shuffle': True, 'stratify': True}
        a, _ = sp.make_splits(self.df, cfg, target='bought')
        b, _ = sp.make_splits(self.df, cfg, target='bought')
        for k in a:
            self.assertTrue(np.array_equal(np.asarray(a[k]), np.asarray(b[k])))
        c, _ = sp.make_splits(self.df, dict(cfg, seed=999), target='bought')
        self.assertFalse(np.array_equal(np.asarray(a['test']), np.asarray(c['test'])))

    def test_group_no_leak(self):
        parts, _ = sp.make_splits(self.df, {'strategy': 'train_test', 'train_frac': 0.8,
                                            'test_frac': 0.2, 'seed': 1, 'shuffle': True,
                                            'stratify': False, 'group_column': 'city'}, target='bought')
        tr_cities = set(self.df.iloc[np.asarray(parts['train'])]['city'])
        te_cities = set(self.df.iloc[np.asarray(parts['test'])]['city'])
        self.assertTrue(tr_cities.isdisjoint(te_cities))

    def test_time_order(self):
        df = make_frame().reset_index(drop=True)
        df['day'] = pd.date_range('2020-01-01', periods=len(df))
        parts, notes = sp.make_splits(df, {'strategy': 'time', 'time_column': 'day',
                                           'train_frac': 0.7, 'val_frac': 0.15, 'test_frac': 0.15})
        self.assertTrue('time-ordered' in notes[0])
        self.assertLess(df.iloc[np.asarray(parts['train'])]['day'].max(),
                        df.iloc[np.asarray(parts['test'])]['day'].min())

    def test_official_passthrough(self):
        df = make_frame().reset_index(drop=True)
        df['split'] = np.where(np.arange(len(df)) % 10 < 7, 'train',
                               np.where(np.arange(len(df)) % 10 < 8, 'validation', 'test'))
        parts, notes = sp.make_splits(df, {'strategy': 'official', 'split_column': 'split'})
        self.assertEqual(len(parts['train']) + len(parts['validation']) + len(parts['test']), len(df))
        self.assertIn('official', notes[0])

    def test_bad_fractions_rejected(self):
        with self.assertRaises(sp.SplitError):
            sp.validate_split_config({'strategy': 'train_val_test', 'train_frac': 0.5,
                                      'val_frac': 0.5, 'test_frac': 0.5})


class PreprocessingTest(unittest.TestCase):
    def test_fit_only_on_train(self):
        # Shifted test distribution must not leak into imputer statistics.
        train = pd.DataFrame({'age': [20.0, 30.0, 40.0], 'city': ['a', 'b', 'a']})
        pre, _ = pp.build_preprocessor({}, ['age'], ['city'])
        from sklearn.pipeline import Pipeline
        pipe = Pipeline([('preprocess', pre),
                         ('estimator', mm.build_estimator('LogisticRegression', {}, 0)[0])])
        pipe.fit(train, pd.Series(['yes', 'no', 'yes']))
        med = pipe.named_steps['preprocess'].named_transformers_['num'].named_steps['impute'].statistics_
        self.assertAlmostEqual(float(med[0]), 30.0)  # train median, unaffected by test
        test = pd.DataFrame({'age': [1000.0], 'city': ['zzz-unknown']})
        out = pipe.named_steps['preprocess'].transform(test)
        self.assertFalse(np.isnan(np.asarray(out, dtype=float)).any())
        self.assertEqual(out.shape[1], 1 + 2)  # 1 numeric + 2 one-hot (a,b; unknown ignored)

    def test_unknown_categories_ignored(self):
        train = pd.DataFrame({'city': ['a', 'b']})
        pre, _ = pp.build_preprocessor({'categorical_columns': ['city']}, [], ['city'])
        pre.fit(train)
        out = pre.transform(pd.DataFrame({'city': ['never-seen']}).astype(object))
        self.assertEqual(np.asarray(out, dtype=float).shape, (1, 2))

    def test_summary_and_validation(self):
        _, spec = pp.build_preprocessor({}, ['age'], ['city'])
        s = pp.summarize_preprocessor(spec)
        self.assertIn('numeric', s)
        self.assertIn('categorical', s)
        with self.assertRaises(pp.PreprocessingError):
            pp.build_preprocessor({'numeric_columns': ['city']}, ['age'], ['city'])
        with self.assertRaises(pp.PreprocessingError):
            pp.build_preprocessor({}, ['age'], ['city'],
                                  ) if False else pp.validate_preprocessing_config(
                {'numeric': {'scaler': 'bogus'}}, ['age'], ['city'])


class PreprocessingSafetyTest(unittest.TestCase):
    """Phase 1/2: target-leak rejection and high-cardinality/dense-memory
    safety checks before fitting, plus sparse compatibility."""

    def test_target_leak_rejected_in_all_fields(self):
        base = {'numeric_columns': ['age'], 'categorical_columns': ['city'],
                'numeric': {'log_columns': []}}
        cases = {
            'numeric': {'numeric_columns': ['age', 'target']},
            'categorical': {'categorical_columns': ['city', 'target']},
            'log': {'numeric': {'log_columns': ['target']}},
        }
        for field, override in cases.items():
            cfg = json.loads(json.dumps(base))
            cfg.update(override)
            if field == 'categorical':
                num_cols, cat_cols = ['age', 'target'], ['city', 'target']
            else:
                num_cols, cat_cols = ['age', 'target'], ['city']
            spec = pp.validate_preprocessing_config(cfg, num_cols, cat_cols)
            with self.assertRaises(pp.PreprocessingValidationError) as ctx:
                pp.validate_preprocessing_target('target', spec)
            self.assertEqual(ctx.exception.code, 'preprocessing_target_leak')
            self.assertIn('target', str(ctx.exception).lower())
            self.assertIn('y', str(ctx.exception).lower())
            self.assertIn(field if field != 'log' else 'log',
                          str(ctx.exception.details['fields']))

    def test_high_cardinality_ids_urls_paths_text_blocked(self):
        X = pd.DataFrame({
            'age': list(range(50)),
            'user_id': list(range(50)),
            'url': [f'https://example.com/{i}' for i in range(50)],
            'path': [f'/var/data/{i}.csv' for i in range(50)],
            'text': [f'alpha beta gamma delta epsilon zeta {i}' for i in range(50)],
            'city': [['a', 'b', 'c'][i % 3] for i in range(50)],
        })
        cfg = {'numeric_columns': ['age'],
               'categorical_columns': ['user_id', 'url', 'path', 'text', 'city']}
        spec = pp.validate_preprocessing_config(
            cfg, ['age', 'user_id', 'url', 'path', 'text', 'city'],
            ['user_id', 'url', 'path', 'text', 'city'])
        with self.assertRaises(pp.PreprocessingSafetyError) as ctx:
            pp.check_cardinality_safety(X, spec['categorical_columns'], spec,
                                       numeric_columns=['age'])
        blocked = {c['column']: c for c in ctx.exception.details['blocking_columns']}
        for col in ('user_id', 'url', 'path', 'text'):
            self.assertIn(col, blocked)
            self.assertTrue(blocked[col]['suggestions'])
        self.assertNotIn('city', blocked, 'low-cardinality column must not block')
        msg = str(ctx.exception)
        self.assertIn('user_id', msg)
        self.assertIn('TF-IDF', msg, 'free-form text should suggest a vectorizer')
        self.assertIn('Estimated dense matrix', msg)

    def test_low_cardinality_passes_and_estimates_memory(self):
        X = pd.DataFrame({'age': list(range(100)), 'city': [f'c{i % 5}' for i in range(100)]})
        cfg = {'numeric_columns': ['age'], 'categorical_columns': ['city']}
        spec = pp.validate_preprocessing_config(cfg, ['age', 'city'], ['city'])
        d = pp.check_cardinality_safety(X, spec['categorical_columns'], spec,
                                       numeric_columns=['age'])
        self.assertEqual(d['checked'], 1)
        self.assertEqual(d['blocking_columns'], [])
        # 100 rows x (1 numeric + 5 one-hot) x 8 bytes x 1.25 overhead
        self.assertEqual(d['estimated_dense_bytes'], 100 * 6 * 8 * 1.25)
        self.assertEqual(d['estimated_dense_width'], 6)

    def test_dense_memory_limit_blocks_but_sparse_effective_does_not(self):
        n = 2000
        X = pd.DataFrame({'age': list(range(n)), 'cat': [f'c{i % 300}' for i in range(n)]})
        cfg = {'numeric_columns': ['age'], 'categorical_columns': ['cat']}
        spec = pp.validate_preprocessing_config(cfg, ['age', 'cat'], ['cat'])
        th = {'max_dense_bytes': 1024 * 1024}  # 1 MiB
        with self.assertRaises(pp.PreprocessingSafetyError) as ctx:
            pp.check_cardinality_safety(X, spec['categorical_columns'], spec,
                                       thresholds=th, numeric_columns=['age'],
                                       sparse_effective=False)
        self.assertIn('memory_limit', str(ctx.exception))
        d = pp.check_cardinality_safety(X, spec['categorical_columns'], spec,
                                       thresholds=th, numeric_columns=['age'],
                                       sparse_effective=True)
        self.assertEqual(d['blocking_columns'], [])
        self.assertTrue(d['sparse_effective'])

    def test_supports_sparse_compatibility(self):
        from ml import models as mm
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import SVC
        from sklearn.ensemble import (RandomForestClassifier,
                                     HistGradientBoostingClassifier)
        from sklearn.naive_bayes import GaussianNB
        self.assertTrue(mm.supports_sparse(LogisticRegression()))
        self.assertTrue(mm.supports_sparse(SVC()))
        self.assertTrue(mm.supports_sparse(RandomForestClassifier()))
        self.assertFalse(mm.supports_sparse(HistGradientBoostingClassifier()))
        self.assertFalse(mm.supports_sparse(GaussianNB()))

    def _run_runner_payload(self, cfg, workdir):
        import subprocess
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cfg_path = os.path.join(workdir, 'config.json')
        with open(cfg_path, 'w') as f:
            json.dump(cfg, f)
        env = dict(os.environ)
        env['PYTHONPATH'] = repo + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        r = subprocess.run(
            [sys.executable, os.path.join(repo, 'ml', 'experiment_runner.py'),
             'run', '--workdir', workdir, '--config', cfg_path],
            capture_output=True, text=True, timeout=120, cwd=repo, env=env)
        lines = [ln for ln in r.stdout.splitlines() if ln.strip().startswith('{')]
        self.assertTrue(lines, r.stderr[-2000:])
        return json.loads(lines[-1])

    def test_sparse_optin_compatible_and_dense_only_fallback(self):
        base = tempfile.mkdtemp(prefix='ml_sparse_')
        ws = 'mlw_sparse0001'
        try:
            df = pd.DataFrame({
                'age': [20 + (i % 50) for i in range(60)],
                'city': [['a', 'b', 'c'][i % 3] for i in range(60)],
                'bought': ['yes' if i % 2 else 'no' for i in range(60)],
            })
            manifest = {'workspace_id': ws, 'source_type': 'upload',
                        'sha256': '0' * 64, 'rows': len(df),
                        'columns': list(df.columns), 'format': 'csv'}
            dm.save_workspace(base, ws, df, manifest)

            def cfg(model_family, sparse):
                return {
                    'workspace_id': ws, 'workspace_base': base,
                    'task': 'classification', 'target_column': 'bought',
                    'feature_columns': ['age', 'city'],
                    'split': {'strategy': 'train_val_test', 'train_frac': 0.7,
                              'val_frac': 0.15, 'test_frac': 0.15, 'seed': 42,
                              'shuffle': True},
                    'preprocessing': {
                        'numeric_columns': ['age'],
                        'categorical_columns': ['city'],
                        'numeric': {'impute': 'median', 'scaler': 'standard'},
                        'categorical': {'impute': 'most_frequent', 'encoder': 'onehot',
                                        'sparse_output': sparse},
                    },
                    'model': {'family': model_family, 'params': {}},
                    'seed': 42, 'limits': {'max_time_sec': 60},
                }

            workdir = tempfile.mkdtemp(prefix='ml_sparse_run_')
            try:
                p1 = self._run_runner_payload(cfg('LogisticRegression', True), workdir)
                self.assertEqual(p1.get('status'), 'finished')
                self.assertTrue(p1['record']['preprocessing_safety']['sparse_effective'],
                                'sparse-capable model should use sparse encoding')
            finally:
                shutil.rmtree(workdir, ignore_errors=True)

            workdir2 = tempfile.mkdtemp(prefix='ml_sparse_run2_')
            try:
                p2 = self._run_runner_payload(cfg('HistGradientBoostingClassifier', True), workdir2)
                self.assertEqual(p2.get('status'), 'finished')
                self.assertFalse(p2['record']['preprocessing_safety']['sparse_effective'],
                                 'dense-only model should fall back to dense')
            finally:
                shutil.rmtree(workdir2, ignore_errors=True)
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_runner_rejects_target_in_preprocessing_structured(self):
        base = tempfile.mkdtemp(prefix='ml_leak_')
        ws = 'mlw_leak000001'
        workdir = tempfile.mkdtemp(prefix='ml_leak_run_')
        try:
            df = pd.DataFrame({
                'age': list(range(60)),
                'city': [i % 3 for i in range(60)],
                'target': [i % 2 for i in range(60)],
            })
            manifest = {'workspace_id': ws, 'source_type': 'upload',
                        'sha256': '0' * 64, 'rows': len(df),
                        'columns': list(df.columns), 'format': 'csv'}
            dm.save_workspace(base, ws, df, manifest)
            cfg = {
                'workspace_id': ws, 'workspace_base': base,
                'task': 'regression', 'target_column': 'target',
                'feature_columns': ['age', 'city'],
                'split': {'strategy': 'train_val_test', 'train_frac': 0.7,
                          'val_frac': 0.15, 'test_frac': 0.15, 'seed': 42,
                          'shuffle': True},
                'preprocessing': {
                    'numeric_columns': ['age', 'target'],
                    'categorical_columns': ['city'],
                    'numeric': {'impute': 'median', 'scaler': 'standard'},
                    'categorical': {'impute': 'most_frequent', 'encoder': 'onehot'},
                },
                'model': {'family': 'LinearRegression', 'params': {}},
                'seed': 42, 'limits': {'max_time_sec': 60},
            }
            payload = self._run_runner_payload(cfg, workdir)
            self.assertEqual(payload.get('status'), 'failed')
            self.assertEqual(payload.get('code'), 'preprocessing_target_leak')
            self.assertIn('target', payload.get('error', '').lower())
            self.assertIn('preprocessing', payload.get('error', '').lower())
            self.assertNotIn('Traceback', payload.get('error', ''))
            self.assertIn('numeric_columns', payload.get('details', {}).get('fields', []))
            self.assertFalse(os.path.exists(os.path.join(workdir, 'model.joblib')),
                             'must fail before fitting')
        finally:
            shutil.rmtree(base, ignore_errors=True)
            shutil.rmtree(workdir, ignore_errors=True)


class ModelsTest(unittest.TestCase):
    def test_catalog_coverage(self):
        from ml.models import CATALOG
        for fam in ('LogisticRegression', 'RandomForestClassifier', 'SVC',
                    'LinearRegression', 'RandomForestRegressor', 'SVR'):
            self.assertIn(fam, CATALOG)

    def test_unknown_family_and_param(self):
        with self.assertRaises(mm.ModelError):
            mm.build_estimator('Nope', {}, 0)
        with self.assertRaises(mm.ModelError):
            mm.build_estimator('Ridge', {'bogus': 1}, 0)

    def test_max_depth_sentinel(self):
        est, merged = mm.build_estimator('RandomForestClassifier', {'max_depth': 0}, 1)
        self.assertIsNone(est.max_depth)
        self.assertIsNone(merged['max_depth'])


class MetricsTest(unittest.TestCase):
    def test_classification_full(self):
        y = np.array(['a', 'a', 'b', 'b'])
        p = np.array(['a', 'b', 'b', 'b'])
        proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7]])
        m = ev.classification_metrics(y, p, proba, labels=['a', 'b'])
        self.assertAlmostEqual(m['accuracy'], 0.75)
        self.assertIsNotNone(m['roc_auc'])
        self.assertIsNotNone(m['pr_auc'])
        self.assertIsNotNone(m['log_loss'])
        self.assertEqual(len(m['per_class']), 2)
        self.assertEqual(len(m['confusion_matrix']), 2)

    def test_no_proba_means_no_probability_metrics(self):
        y = np.array(['a', 'b', 'b'])
        m = ev.classification_metrics(y, y, None, labels=['a', 'b'])
        self.assertIsNone(m['roc_auc'])
        self.assertIsNone(m['pr_auc'])
        self.assertIsNone(m['log_loss'])
        self.assertIsNone(m['roc_curve'])
        self.assertAlmostEqual(m['accuracy'], 1.0)

    def test_regression(self):
        m = ev.regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
        self.assertAlmostEqual(m['mae'], 0.0)
        self.assertAlmostEqual(m['rmse'], 0.0)
        self.assertAlmostEqual(m['r2'], 1.0)


class EndToEndTest(unittest.TestCase):
    def test_full_run_and_artifacts(self):
        import subprocess
        tmp = tempfile.mkdtemp(prefix='mltest_')
        try:
            df = make_frame(n=120, seed=3)
            df.to_csv(os.path.join(tmp, 'data.csv'), index=False)
            ws = 'mlw_aaaaaaaaaaaa'
            os.makedirs(os.path.join(tmp, 'ws', ws))
            import shutil as _sh
            _sh.copy(os.path.join(tmp, 'data.csv'), os.path.join(tmp, 'ws', ws, 'data.csv'))
            cfg = {
                'experiment_id': 'exp_bbbbbbbbbbbb',
                'workspace_id': ws,
                'workspace_base': os.path.join(tmp, 'wsbase'),
                'task': 'classification',
                'target_column': 'bought',
                'feature_columns': None,
                'dataset_view': {},
                'split': {'strategy': 'train_val_test', 'train_frac': 0.7, 'val_frac': 0.15,
                          'test_frac': 0.15, 'seed': 42, 'shuffle': True, 'stratify': True},
                'preprocessing': {},
                'model': {'family': 'LogisticRegression', 'params': {}},
                'seed': 42,
                'cv': {'method': 'stratified', 'folds': 3, 'scoring': 'f1_macro', 'seed': 42},
                'search': None,
            }
            # point the runner at our scratch workspace layout
            os.makedirs(os.path.join(tmp, 'wsbase', 'ml_workspaces', ws))
            _sh.copy(os.path.join(tmp, 'data.csv'),
                     os.path.join(tmp, 'wsbase', 'ml_workspaces', ws, 'data.csv'))
            with open(os.path.join(tmp, 'wsbase', 'ml_workspaces', ws, 'manifest.json'), 'w') as f:
                json.dump({'workspace_id': ws, 'source_type': 'upload',
                           'source_name': 'test.csv', 'sha256': 'test'}, f)
            workdir = os.path.join(tmp, 'exp')
            os.makedirs(workdir)
            cfg_path = os.path.join(workdir, 'config.json')
            with open(cfg_path, 'w') as f:
                json.dump(cfg, f)
            repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            r = subprocess.run([sys.executable, os.path.join(repo, 'ml', 'experiment_runner.py'),
                                'run', '--workdir', workdir, '--config', cfg_path],
                               capture_output=True, text=True, timeout=300, cwd=repo)
            last = None
            for line in r.stdout.strip().split('\n'):
                line = line.strip()
                if line.startswith('{') and line.endswith('}'):
                    try:
                        last = json.loads(line)
                    except Exception:
                        pass
            self.assertIsNotNone(last, 'runner produced no result line; stderr: %s' % r.stderr[-2000:])
            self.assertEqual(last.get('status'), 'finished', 'stderr: %s' % r.stderr[-2000:])
            for fn in ('config.json', 'metrics.json', 'model.joblib', 'split.joblib', 'experiment.json'):
                self.assertTrue(os.path.exists(os.path.join(workdir, fn)), fn)
            rec = json.load(open(os.path.join(workdir, 'experiment.json')))
            self.assertEqual(rec['status'], 'finished')
            self.assertIn('test', rec['metrics'])
            self.assertIn('cv', rec['metrics'])
            # Summarized API schema: both F1 variants must be present as
            # flat keys (regression: UI read nested macro.f1 and showed dashes).
            for split in ('train', 'validation', 'test'):
                if split in rec['metrics']:
                    self.assertIn('f1_macro', rec['metrics'][split])
                    self.assertIn('f1_weighted', rec['metrics'][split])
            # reload + predict from the artifact
            bundle = se.load_joblib(os.path.join(workdir, 'model.joblib'))
            self.assertIn('pipeline', bundle)
            X = df[bundle['feature_columns']].head(5)
            pred = bundle['pipeline'].predict(X)
            self.assertEqual(len(pred), 5)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_search_limits(self):
        from ml.experiment_runner import _expand_search_space
        self.assertEqual(_expand_search_space({}), {})
        space = _expand_search_space({'a': [1, 2], 'b': {'low': 0, 'high': 1, 'steps': 3}})
        self.assertEqual(space['a'], [1, 2])
        self.assertEqual(len(space['b']), 3)


class HfConfigTest(unittest.TestCase):
    """Config/subset passthrough for HF ingestion (no network: the datasets
    library is stubbed; only argument routing is exercised)."""

    def _fake_datasets(self, record):
        import types
        fake = types.ModuleType('datasets')

        class FakeDS:
            def to_pandas(self):
                import pandas as pd
                return pd.DataFrame({'x': [1, 2], 'y': ['a', 'b']})

        def load_dataset(dataset_id, name=None, split=None, streaming=False):
            record['dataset_id'] = dataset_id
            record['name'] = name
            record['split'] = split
            return FakeDS()

        fake.load_dataset = load_dataset
        return fake

    def test_config_reaches_loader(self):
        import sys
        record = {}
        sys.modules['datasets'] = self._fake_datasets(record)
        try:
            df, _ = dm.load_frame_from_hf('owner/ds', split='train', max_rows=10, config='plain_text')
            self.assertEqual(len(df), 2)
            self.assertEqual(record['name'], 'plain_text')
            self.assertEqual(record['split'], 'train')
        finally:
            sys.modules.pop('datasets', None)

    def test_no_config_passes_none(self):
        import sys
        record = {}
        sys.modules['datasets'] = self._fake_datasets(record)
        try:
            dm.load_frame_from_hf('owner/ds', split=None, max_rows=10)
            self.assertIsNone(record['name'])
        finally:
            sys.modules.pop('datasets', None)

    def test_invalid_config_rejected_without_network(self):
        import sys
        record = {}
        sys.modules['datasets'] = self._fake_datasets(record)
        try:
            with self.assertRaises(dm.DatasetError):
                dm.load_frame_from_hf('owner/ds', split='train', max_rows=10, config='   ')
        finally:
            sys.modules.pop('datasets', None)

    def test_chained_cause_preserved_and_first_failure_logged(self):
        # Regression: DatasetGenerationError("An error occurred while
        # generating the dataset") hides the real cause in `from e`.
        # The loader must keep the chain in the error and log the first
        # failure's traceback server-side (stderr), without leaking paths
        # beyond the library's own message.
        import io
        import sys
        import types
        from contextlib import redirect_stderr
        fake = types.ModuleType('datasets')

        def load_dataset(dataset_id, name=None, split=None, streaming=False):
            try:
                raise OSError('disk full writing arrow file')
            except OSError as cause:
                raise Exception('An error occurred while generating the dataset') from cause

        fake.load_dataset = load_dataset
        sys.modules['datasets'] = fake
        try:
            buf = io.StringIO()
            with redirect_stderr(buf):
                with self.assertRaises(dm.DatasetError) as ctx:
                    dm.load_frame_from_hf('owner/ds', split='train', max_rows=10)
            msg = str(ctx.exception)
            self.assertIn('Could not load Hugging Face dataset', msg)
            self.assertIn('caused by', msg)
            self.assertIn('OSError', msg)
            self.assertIn('Traceback', buf.getvalue())
        finally:
            sys.modules.pop('datasets', None)


class HfIngestErrorsTest(unittest.TestCase):
    """Ingestion failure taxonomy (no network except where noted).

    The classifier maps real exception shapes to user-facing codes without
    tracebacks; the split fallback is exercised with a stubbed loader.
    """

    def _classifier(self):
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from ml.experiment_runner import _classify_ingest_error
        return _classify_ingest_error

    def test_missing_dependency(self):
        code, msg = self._classifier()(ModuleNotFoundError("No module named 'datasets'"))
        self.assertEqual(code, 'hf_dependency_error')
        self.assertNotIn('Traceback', msg)

    def test_dataset_not_found_shapes(self):
        for text in ("Dataset 'x' doesn't exist on the Hub or cannot be accessed.",
                     "Couldn't find dataset 'x'", '404 Client Error'):
            code, msg = self._classifier()(ValueError(text))
            self.assertEqual(code, 'hf_dataset_not_found', text)
            self.assertEqual(msg, 'Dataset could not be found.')

    def test_gated_shapes(self):
        for text in ('GatedRepoError: You must be authenticated (401)',
                     '403 Forbidden for repo'):
            code, _ = self._classifier()(ValueError(text))
            self.assertEqual(code, 'hf_auth_error', text)

    def test_config_split_shapes(self):
        code, msg = self._classifier()(
            ValueError("BuilderConfig 'nope' not found. Available: ['default']"))
        self.assertEqual(code, 'hf_config_not_found')
        code, msg = self._classifier()(
            ValueError('Unknown split "zzz". Should be one of ["train", "test"]'))
        self.assertEqual(code, 'hf_split_not_found')
        self.assertIn('split', msg)

    def test_network_and_rate_shapes(self):
        code, _ = self._classifier()(ConnectionError('Connection aborted by peer'))
        self.assertEqual(code, 'hf_network_error')
        code, _ = self._classifier()(ValueError('429 Too Many Requests'))
        self.assertEqual(code, 'hf_rate_limited')

    def test_conversion_shape(self):
        code, msg = self._classifier()(
            ValueError('to_pandas failed: pyarrow.lib.ArrowInvalid: struct arrays'))
        self.assertEqual(code, 'hf_conversion_error')
        self.assertIn('tabular', msg)

    def test_split_fallback_uses_dataset_dict(self):
        # Direct split load fails -> loader falls back to DatasetDict select.
        import sys
        import types
        import pandas as pd
        calls = {}

        class FakeSplit:
            def __init__(self, rows):
                self._rows = rows

            def to_pandas(self):
                return pd.DataFrame(self._rows)

        class FakeDict(dict):
            pass

        fake = types.ModuleType('datasets')

        def load_dataset(dataset_id, name=None, split=None, streaming=False):
            calls.setdefault('calls', []).append((name, split))
            if split is not None:
                raise ValueError('Unknown split "%s". Should be one of ["train", "test"]' % split)
            d = FakeDict()
            d['train'] = FakeSplit([{'x': 1}, {'x': 2}])
            d['test'] = FakeSplit([{'x': 3}])
            return d

        fake.load_dataset = load_dataset
        sys.modules['datasets'] = fake
        try:
            df, info = dm.load_frame_from_hf('owner/ds', split='test', max_rows=10)
            self.assertEqual(len(df), 1)
            self.assertEqual(calls['calls'][0], (None, 'test'))
        finally:
            sys.modules.pop('datasets', None)

    def test_invalid_split_message(self):
        import sys
        import types
        fake = types.ModuleType('datasets')

        def load_dataset(dataset_id, name=None, split=None, streaming=False):
            if split is not None:
                raise ValueError('Unknown split "%s".' % split)
            return {'train': None}

        fake.load_dataset = load_dataset
        sys.modules['datasets'] = fake
        try:
            with self.assertRaises(dm.DatasetError) as ctx:
                dm.load_frame_from_hf('owner/ds', split='zzz', max_rows=10)
            self.assertIn('zzz', str(ctx.exception))
        finally:
            sys.modules.pop('datasets', None)

    def test_tabular_conversion_shapes(self):
        # Real datasets objects, no network: ClassLabel, text, list columns.
        # This exercises the REAL `datasets` library conversion semantics;
        # skip honestly (with reason) in minimal environments that do not
        # have it installed — CI installs datasets deliberately.
        try:
            from datasets import Dataset, Features, Value, ClassLabel, Sequence
        except ImportError as e:
            self.skipTest('the real `datasets` library is not installed in this environment (%s)' % e)
        feats = Features({'text': Value('string'),
                          'label': ClassLabel(names=['neg', 'pos']),
                          'tags': Sequence(Value('int32'))})
        ds = Dataset.from_dict({'text': ['good', 'bad'], 'label': [1, 0],
                                'tags': [[1, 2], [3]]}, features=feats)
        df = ds.to_pandas()
        # Loader flattening keeps the frame tabular (lists/arrays -> JSON strings).
        import json as _json
        import numpy as _np
        for c in list(df.columns):
            if not len(df):
                break
            v0 = df[c].iloc[0]
            if isinstance(v0, _np.ndarray):
                df[c] = df[c].map(lambda v: _json.dumps(
                    v.tolist() if isinstance(v, _np.ndarray) else v, default=str))
            elif isinstance(v0, (list, dict)):
                df[c] = df[c].map(lambda v: _json.dumps(v, default=str))
        self.assertEqual(list(df.columns), ['text', 'label', 'tags'])
        self.assertEqual(df['tags'].iloc[0], '[1, 2]')
        self.assertTrue(set(df['label'].tolist()) <= {0, 1})

    def test_loader_flattens_ndarray_columns(self):
        # End-to-end through load_frame_from_hf with a stubbed loader whose
        # to_pandas yields numpy arrays (the previously missed case).
        import sys
        import types
        import numpy as _np
        import pandas as _pd

        class FakeSplit:
            def to_pandas(self):
                return _pd.DataFrame({'x': [1, 2],
                                      'tags': [_np.array([1, 2]), _np.array([3])]})

        fake = types.ModuleType('datasets')

        def load_dataset(dataset_id, name=None, split=None, streaming=False):
            return FakeSplit()

        fake.load_dataset = load_dataset
        sys.modules['datasets'] = fake
        try:
            df, _ = dm.load_frame_from_hf('owner/ds', split='train', max_rows=10)
            self.assertEqual(df['tags'].iloc[0], '[1, 2]')
            self.assertEqual(df['tags'].iloc[1], '[3]')
        finally:
            sys.modules.pop('datasets', None)


class HfStreamingIngestTest(unittest.TestCase):
    """Bounded HF streaming ingestion, split resolution, explicit fallback and
    error taxonomy. All Hugging Face access is stubbed (offline)."""

    def _install(self, fake):
        if not hasattr(self, '_saved_datasets'):
            self._saved_datasets = sys.modules.get('datasets')
        sys.modules['datasets'] = fake

    def _restore(self):
        if getattr(self, '_saved_datasets', None) is None:
            sys.modules.pop('datasets', None)
        else:
            sys.modules['datasets'] = self._saved_datasets

    def tearDown(self):
        self._restore()
        os.environ.pop('HF_NON_STREAMING_FALLBACK', None)
        os.environ.pop('HF_NON_STREAMING_MAX_BYTES', None)

    def _fake_loader(self, splits, *, streaming_error=False, error_message=None,
                     materialize_fallback=False, records=None):
        created = []
        mappings = []

        class Iterable:
            def __init__(self, rows):
                self._rows = rows
                self.consumed = 0
                self.features = None

            def __iter__(self):
                for row in self._rows:
                    self.consumed += 1
                    yield row

        class Materialized:
            def __init__(self, rows):
                self._df = pd.DataFrame(rows)
                self.features = None

            def to_pandas(self):
                return self._df.copy()

        fake = types.ModuleType('datasets')

        def load_dataset(dataset_id, name=None, split=None, streaming=False):
            if records is not None:
                records.append({'dataset_id': dataset_id, 'name': name,
                                'split': split, 'streaming': streaming})
            if streaming and streaming_error:
                raise ValueError(error_message or 'Streaming not supported for this dataset')
            if split is None:
                mapping = {}
                for key, rows in splits.items():
                    obj = (Materialized(rows)
                           if (materialize_fallback and not streaming) else Iterable(rows))
                    created.append(obj)
                    mapping[key] = obj
                mappings.append(mapping)
                return mapping
            if split in splits:
                obj = (Materialized(splits[split])
                       if (materialize_fallback and not streaming) else Iterable(splits[split]))
                created.append(obj)
                return obj
            raise ValueError(f'Unknown split {split!r}. Should be one of {list(splits)}')

        fake.load_dataset = load_dataset
        fake._created = created
        fake._mappings = mappings
        return fake

    def test_streaming_respects_max_rows_and_bounded_consumption(self):
        records = []
        splits = {'train': [{'x': i, 's': f'v{i}'} for i in range(100)],
                  'test': [{'x': 1}]}
        fake = self._fake_loader(splits, records=records)
        self._install(fake)
        df, info = dm.load_frame_from_hf('owner/ds', split='train', max_rows=10)
        self.assertEqual(len(df), 10)
        self.assertTrue(info['truncated'])
        self.assertEqual(info['mode'], 'streaming')
        self.assertFalse(info['fallback'])
        self.assertEqual(info['source_kind'], 'iterable_dataset')
        self.assertEqual(list(df.columns), ['x', 's'])
        self.assertEqual(int(df['x'].iloc[0]), 0)
        self.assertEqual(int(df['x'].iloc[-1]), 9)
        self.assertEqual(str(df['x'].dtype), 'int64')
        # 10 retained rows plus one probe row to detect truncation; never 100.
        self.assertEqual(fake._created[0].consumed, 11)
        self.assertLess(fake._created[0].consumed, 100)
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]['streaming'])
        self.assertEqual(records[0]['split'], 'train')

    def test_streaming_preserves_columns_types_and_nested_flattening(self):
        splits = {'train': [
            {'n': 1, 'name': 'a', 'tags': [1, 2]},
            {'n': 2, 'name': 'b', 'tags': [3]},
        ]}
        fake = self._fake_loader(splits)
        self._install(fake)
        df, info = dm.load_frame_from_hf('owner/ds', split='train', max_rows=10)
        self.assertEqual(list(df.columns), ['n', 'name', 'tags'])
        self.assertEqual(str(df['n'].dtype), 'int64')
        self.assertEqual(df['tags'].iloc[0], '[1, 2]')
        self.assertEqual(df['tags'].iloc[1], '[3]')
        self.assertFalse(info['truncated'])
        self.assertEqual(len(df), 2)

    def test_no_split_prefers_train_and_does_not_touch_other_splits(self):
        splits = {'train': [{'x': i} for i in range(5)],
                  'test': [{'x': 999} for _ in range(100)]}
        fake = self._fake_loader(splits)
        self._install(fake)
        df, info = dm.load_frame_from_hf('owner/ds', split=None, max_rows=1000)
        self.assertEqual(info['split'], 'train')
        self.assertEqual(len(df), 5)
        self.assertFalse(info['truncated'])
        mapping = fake._mappings[0]
        self.assertEqual(len(mapping['train']._rows), 5)
        self.assertEqual(mapping['train'].consumed, 5)
        self.assertEqual(mapping['test'].consumed, 0)

    def test_no_split_falls_back_to_first_available_split(self):
        splits = {'validation': [{'x': i} for i in range(3)],
                  'test': [{'x': i} for i in range(4)]}
        fake = self._fake_loader(splits)
        self._install(fake)
        df, info = dm.load_frame_from_hf('owner/ds', split=None, max_rows=100)
        self.assertEqual(info['split'], 'validation')
        self.assertEqual(len(df), 3)

    def test_missing_splits_structured_error_and_no_full_retry(self):
        records = []
        fake = self._fake_loader({'train': [{'x': 1}], 'test': [{'x': 2}]}, records=records)
        self._install(fake)
        with self.assertRaises(dm.DatasetError) as ctx:
            dm.load_frame_from_hf('owner/ds', split='zzz', max_rows=10)
        self.assertEqual(getattr(ctx.exception, 'code', None), 'hf_split_not_found')
        self.assertIn('zzz', str(ctx.exception))
        self.assertIn('train', str(ctx.exception))
        self.assertTrue(all(r['streaming'] for r in records))

        records2 = []
        fake2 = self._fake_loader({}, records=records2)
        self._install(fake2)
        with self.assertRaises(dm.DatasetError) as ctx2:
            dm.load_frame_from_hf('owner/ds', split=None, max_rows=10)
        self.assertEqual(getattr(ctx2.exception, 'code', None), 'hf_split_not_found')
        self.assertIn('no splits', str(ctx2.exception))
        self.assertTrue(all(r['streaming'] for r in records2))

    def test_split_load_failure_recovers_streaming_without_full_download(self):
        import types
        records = []

        class Iterable:
            def __init__(self, rows):
                self._rows = rows

            def __iter__(self):
                for row in self._rows:
                    yield row

        fake = types.ModuleType('datasets')

        def load_dataset(dataset_id, name=None, split=None, streaming=False):
            records.append({'split': split, 'streaming': streaming})
            if streaming and split is not None:
                raise RuntimeError('transient split load failure')
            if split is None:
                return {'train': Iterable([{'x': 1}, {'x': 2}]),
                        'test': Iterable([{'x': 3}])}
            return Iterable([{'x': 99}])

        fake.load_dataset = load_dataset
        self._install(fake)
        df, info = dm.load_frame_from_hf('owner/ds', split='train', max_rows=10)
        self.assertEqual(len(df), 2)
        self.assertEqual(info['mode'], 'streaming')
        self.assertEqual(info['fallback'], 'split-recovery')
        # Recovery used a lazy no-split streaming mapping; no full download.
        self.assertTrue(all(r['streaming'] for r in records))

    def test_budget_refuses_unbounded_non_streaming_download(self):
        records = []
        fake = self._fake_loader({'train': [{'x': i} for i in range(50)]},
                                 streaming_error=True,
                                 materialize_fallback=True, records=records)
        self._install(fake)
        os.environ['HF_NON_STREAMING_FALLBACK'] = '1'
        os.environ['HF_NON_STREAMING_MAX_BYTES'] = '1024'
        original = dm._hf_repo_size_bytes
        dm._hf_repo_size_bytes = lambda *a, **k: 10 ** 9
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(dm.DatasetError) as ctx:
                    dm.load_frame_from_hf('owner/ds', split='train', max_rows=10)
        finally:
            dm._hf_repo_size_bytes = original
        self.assertEqual(getattr(ctx.exception, 'code', None), 'hf_streaming_unsupported')
        self.assertIn('exceeding', str(ctx.exception))
        # The budget was checked before any non-streaming download.
        self.assertTrue(all(r['streaming'] for r in records))
        from ml.experiment_runner import _classify_ingest_error
        code, msg = _classify_ingest_error(ctx.exception)
        self.assertEqual(code, 'hf_streaming_unsupported')
        self.assertNotIn('Traceback', msg)

    def test_unsupported_streaming_uses_bounded_explicit_fallback(self):
        records = []
        splits = {'train': [{'x': i} for i in range(50)]}
        fake = self._fake_loader(splits, streaming_error=True,
                                error_message='Streaming not supported for this script-based dataset',
                                materialize_fallback=True, records=records)
        self._install(fake)
        os.environ['HF_NON_STREAMING_FALLBACK'] = '1'
        df, info = dm.load_frame_from_hf('owner/ds', split='train', max_rows=7)
        self.assertEqual(len(df), 7)
        self.assertTrue(info['truncated'])
        self.assertEqual(info['mode'], 'non-streaming-fallback')
        self.assertTrue(info['fallback'])
        self.assertTrue(any((not r['streaming']) and r['split'] == 'train' for r in records))

    def test_fallback_disabled_never_downloads_full_dataset(self):
        records = []
        fake = self._fake_loader({'train': [{'x': i} for i in range(50)]},
                                 streaming_error=True,
                                 error_message='Streaming not supported for this dataset',
                                 materialize_fallback=True, records=records)
        self._install(fake)
        os.environ['HF_NON_STREAMING_FALLBACK'] = '0'
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(dm.DatasetError) as ctx:
                dm.load_frame_from_hf('owner/ds', split='train', max_rows=10)
        self.assertEqual(getattr(ctx.exception, 'code', None), 'hf_streaming_unsupported')
        self.assertTrue(all(r['streaming'] for r in records))

    def test_config_and_split_are_passed_to_streaming_load(self):
        records = []
        fake = self._fake_loader({'train': [{'x': i} for i in range(5)]}, records=records)
        self._install(fake)
        df, info = dm.load_frame_from_hf('owner/ds', split='train', max_rows=10,
                                        config='plain_text')
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['name'], 'plain_text')
        self.assertEqual(records[0]['split'], 'train')
        self.assertTrue(records[0]['streaming'])
        self.assertEqual(len(df), 5)
        self.assertEqual(info['mode'], 'streaming')

    def test_definitive_load_error_skips_fallback_and_preserves_taxonomy(self):
        records = []
        fake = self._fake_loader({'train': [{'x': 1}]},
                                 streaming_error=True,
                                 error_message="Dataset 'owner/ds' doesn't exist on the Hub or cannot be accessed.",
                                 records=records)
        self._install(fake)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(dm.DatasetError) as ctx:
                dm.load_frame_from_hf('owner/ds', split='train', max_rows=10)
        self.assertTrue(all(r['streaming'] for r in records))
        from ml.experiment_runner import _classify_ingest_error
        code, msg = _classify_ingest_error(ctx.exception)
        self.assertEqual(code, 'hf_dataset_not_found')
        self.assertNotIn('Traceback', msg)

    def test_streaming_preserves_real_schema_and_dtypes(self):
        try:
            import datasets as real_datasets
            from datasets import Features, IterableDataset, Value
        except Exception:
            self.skipTest('the real datasets library is not installed')
        yielded = []

        def gen():
            for i in range(100):
                yielded.append(i)
                yield {'n': i, 'name': f'v{i}'}

        ds = IterableDataset.from_generator(
            gen, features=Features({'n': Value('int64'), 'name': Value('string')}))
        original = real_datasets.load_dataset
        real_datasets.load_dataset = lambda *a, **k: ds
        try:
            df, info = dm.load_frame_from_hf('owner/ds', split='train', max_rows=10)
        finally:
            real_datasets.load_dataset = original
        self.assertEqual(list(df.columns), ['n', 'name'])
        self.assertEqual(str(df['n'].dtype), 'int64')
        self.assertEqual(len(df), 10)
        self.assertTrue(info['truncated'])
        self.assertLessEqual(len(yielded), 11)


class IngestDiagnosticsTest(unittest.TestCase):
    """Structured diagnostics on ingestion failure: root cause type/message,
    failing operation, relevant paths, and statvfs free space — allowlist
    only (no env vars, no tokens, no tracebacks). Feeds the Node side which
    forwards a sanitized copy to the browser."""

    def test_save_workspace_quota_failure_carries_diagnostics(self):
        base = tempfile.mkdtemp(prefix='mlws_diag_')
        try:
            df = pd.DataFrame({'x': [1, 2, 3]})
            orig_to_csv = pd.DataFrame.to_csv

            def quota_to_csv(self, *a, **kw):
                err = OSError(122, 'Disk quota exceeded')
                err.filename = os.path.join(base, 'ml_workspaces', 'mlw_diag000000', 'data.csv')
                raise err

            pd.DataFrame.to_csv = quota_to_csv
            try:
                with self.assertRaises(dm.DatasetError) as ctx:
                    dm.save_workspace(base, 'mlw_diag000000', df, {'workspace_id': 'mlw_diag000000'})
            finally:
                pd.DataFrame.to_csv = orig_to_csv
            d = getattr(ctx.exception, 'diagnostics', None)
            self.assertIsNotNone(d, 'diagnostics attached to DatasetError')
            self.assertEqual(d['errno'], 122)
            self.assertEqual(d['root_cause_type'], 'OSError')
            self.assertIn('quota', d['root_cause_message'].lower())
            self.assertEqual(d['failing_operation'], 'save_workspace:write data.csv')
            self.assertTrue(any(p.endswith('data.csv') for p in d['paths']),
                            'failing path listed: %s' % d['paths'])
            self.assertTrue(d['disk'], 'statvfs free space captured')
            for entry in d['disk']:
                self.assertIn('free_bytes', entry)
            self.assertNotIn('env', d)
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_load_failure_carries_cause_chain(self):
        import sys
        import types

        class FakeErr(Exception):
            pass

        fake = types.ModuleType('datasets')

        def load_dataset(dataset_id, name=None, split=None, streaming=False):
            try:
                raise OSError(28, 'No space left on device')
            except OSError as cause:
                raise FakeErr('An error occurred while generating the dataset') from cause

        fake.load_dataset = load_dataset
        # The real `datasets` library exposes cache configuration the
        # diagnostics collector reads (ml/dataset_manager._hf_cache_paths).
        # In a clean CI environment the real library is not installed, so the
        # fake must provide the same surface — otherwise the cache-path part
        # of the diagnostics is environment-dependent (present on dev
        # machines, silently empty in CI).
        fake_config = types.ModuleType('datasets.config')
        fake_config.HF_DATASETS_CACHE = '/tmp/fake-hf/datasets'
        fake_config.DOWNLOADED_DATASETS_PATH = '/tmp/fake-hf/downloads'
        fake_config.DEFAULT_CACHE_PATH = '/tmp/fake-hf/default'
        fake.config = fake_config
        sys.modules['datasets'] = fake
        try:
            with self.assertRaises(dm.DatasetError) as ctx:
                dm.load_frame_from_hf('owner/ds', split='train', max_rows=10)
        finally:
            sys.modules.pop('datasets', None)
        d = getattr(ctx.exception, 'diagnostics', None)
        self.assertIsNotNone(d)
        self.assertEqual(d['error_type'], 'FakeErr')
        self.assertEqual(d['root_cause_type'], 'OSError')
        self.assertEqual(d['errno'], 28)
        self.assertEqual(d['failing_operation'], 'load_dataset')
        self.assertTrue(d['paths'], 'HF cache paths listed for disk diagnosis')
        self.assertIn('/tmp/fake-hf/datasets', d['paths'],
                      'library-derived HF cache path present regardless of environment')
        self.assertTrue(d['disk'], 'statvfs captured for the listed paths')

    def test_runner_error_payload_includes_diagnostics(self):
        import io
        import sys
        from contextlib import redirect_stdout
        import ml.experiment_runner as er
        base = tempfile.mkdtemp(prefix='mlws_runner_')
        try:
            err = OSError(122, 'Disk quota exceeded')
            payload_d = er._diagnostics_for(err, base, 'mlw_diag000000')
            self.assertEqual(payload_d['errno'], 122)
            self.assertTrue(any('mlw_diag000000' in p for p in payload_d['paths']),
                            'workspace path added: %s' % payload_d['paths'])
            self.assertTrue(payload_d['disk'], 'workspace statvfs captured')
            buf = io.StringIO()
            with redirect_stdout(buf):
                with self.assertRaises(SystemExit):
                    er._fail('boom', 'ingest_error', payload_d)
            out = json.loads(buf.getvalue().strip().split('\n')[-1])
            self.assertEqual(out['type'], 'error')
            self.assertEqual(out['diagnostics']['errno'], 122)
            self.assertNotIn('Traceback', out['error'])
        finally:
            shutil.rmtree(base, ignore_errors=True)


class MetricsSummaryTest(unittest.TestCase):
    """_summarize_metrics must flatten classification F1 values into the
    API schema: f1_macro from macro.f1 AND f1_weighted from weighted.f1.
    The fixture uses DISTINCT values so accidental field swapping fails."""

    @staticmethod
    def _fixture(macro_f1, weighted_f1, task='classification'):
        m = {'task': task, 'accuracy': 0.8, 'balanced_accuracy': 0.7,
             'roc_auc': 0.85, 'pr_auc': 0.75, 'log_loss': 0.4}
        if task == 'classification':
            if macro_f1 is not None or weighted_f1 is not None:
                m['macro'] = {'precision': 0.6, 'recall': 0.5, 'f1': macro_f1}
                m['weighted'] = {'precision': 0.8, 'recall': 0.8, 'f1': weighted_f1}
        else:
            m.update({'mae': 12.5, 'mse': 300.0, 'rmse': 17.3, 'r2': 0.65})
        return m

    def test_classification_summary_has_both_f1_flat(self):
        import ml.experiment_runner as er
        metrics = {'task': 'classification',
                   'train': self._fixture(0.5, 0.9),
                   'test': self._fixture(0.25, 0.875)}
        out = er._summarize_metrics(metrics)
        self.assertEqual(out['task'], 'classification')
        # Distinct macro/weighted values catch accidental swapping.
        self.assertAlmostEqual(out['train']['f1_macro'], 0.5)
        self.assertAlmostEqual(out['train']['f1_weighted'], 0.9)
        self.assertAlmostEqual(out['test']['f1_macro'], 0.25)
        self.assertAlmostEqual(out['test']['f1_weighted'], 0.875)
        # Flat schema preserved (no nested macro/weighted objects).
        self.assertNotIn('macro', out['train'])
        self.assertNotIn('weighted', out['train'])
        self.assertAlmostEqual(out['train']['accuracy'], 0.8)

    def test_summary_missing_f1_groups_stays_null(self):
        import ml.experiment_runner as er
        # Split metrics without macro/weighted groups (e.g. older artifacts):
        # summary must emit None without raising.
        out = er._summarize_metrics({'task': 'classification',
                                     'test': self._fixture(None, None)})
        self.assertIsNone(out['test']['f1_macro'])
        self.assertIsNone(out['test']['f1_weighted'])

    def test_regression_summary_unchanged(self):
        import ml.experiment_runner as er
        out = er._summarize_metrics({'task': 'regression',
                                     'test': self._fixture(None, None, task='regression')})
        self.assertEqual(sorted(out['test'].keys()),
                         ['mae', 'mse', 'r2', 'rmse'])
        self.assertNotIn('f1_macro', out['test'])
        self.assertNotIn('f1_weighted', out['test'])


class RunnerImportRobustnessTest(unittest.TestCase):
    """experiment_runner must import without heavy deps, and every command
    must emit a structured dependency error (never a bare traceback) when
    a package is missing. Uses `python -S` (no site-packages) as the
    missing-dependency environment — no network needed."""

    def _run_nosite(self, *argv):
        import subprocess
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ)
        env['PYTHONPATH'] = repo + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        return subprocess.run(
            [sys.executable, '-S', os.path.join(repo, 'ml', 'experiment_runner.py')] + list(argv),
            capture_output=True, text=True, timeout=120, cwd=repo, env=env)

    def test_module_import_needs_no_heavy_deps(self):
        import subprocess
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ)
        env['PYTHONPATH'] = repo + (os.pathsep + env.get('PYTHONPATH', ''))
        r = subprocess.run(
            [sys.executable, '-S', '-c', 'import ml.experiment_runner; print("import OK")'],
            capture_output=True, text=True, timeout=120, env=env)
        self.assertEqual(r.returncode, 0, r.stderr[-1000:])
        self.assertIn('import OK', r.stdout)

    def test_missing_dep_emits_structured_error(self):
        r = self._run_nosite('dataset-ingest-hf', '--ws', 'mlw_aaaaaaaaaaaa',
                             '--workspace-base', tempfile.gettempdir(),
                             '--dataset-id', 'scikit-learn/iris',
                             '--config', 'default', '--split', 'train',
                             '--max-rows', '50000')
        self.assertNotEqual(r.returncode, 0)
        payload = json.loads(r.stdout.strip().split('\n')[-1])
        self.assertEqual(payload.get('type'), 'error')
        self.assertEqual(payload.get('code'), 'hf_dependency_error')
        self.assertIn('joblib', payload.get('error', ''))
        self.assertNotIn('Traceback', payload.get('error', ''))


if __name__ == '__main__':
    unittest.main(verbosity=2)
