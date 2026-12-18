"""Regression tests for the model-inspection fallback in training_runner.run_training.

The consecutive `except Exception` handlers around hf_loader inspection made
the task-default fallback unreachable. These tests cover:

  * inspection/resolution failure -> task default, original error preserved
  * fallback success -> the task default class is used and can load
  * fallback failure -> the original inspection error is not masked
  * the normal inspection path (including the task head override) still works

Run directly:  python3 test/training_runner_inspection_fallback.py
"""
import argparse
import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import training_runner


class _FakeTokenizer:
    pad_token = 'PAD'
    eos_token = 'EOS'
    pad_token_id = 0
    eos_token_id = 1

    def __len__(self):
        return 100

    def __call__(self, texts, **kwargs):
        n = len(texts)
        return {'input_ids': [[1, 2, 3]] * n, 'attention_mask': [[1, 1, 1]] * n}


class _FakeDataset:
    def __init__(self, n=20):
        self._n = n
        self.column_names = ['text', 'label', 'labels']
        self.features = {'text': {}, 'label': {}}

    def __len__(self):
        return self._n

    def __getitem__(self, key):
        if key == 'text':
            return [f'sentence {i}' for i in range(self._n)]
        if key in ('label', 'labels'):
            return [i % 2 for i in range(self._n)]
        raise KeyError(key)

    def map(self, fn, batched=True, remove_columns=None, **kwargs):
        # Emulate the tokenized output without running the tokenizer. The
        # integration test stops at model load, so tokenization itself is not
        # exercised here.
        self.column_names = ['input_ids', 'attention_mask', 'labels']
        return self

    def train_test_split(self, **kwargs):
        raise AssertionError('validation_split should be 0 in this test')


def _runner_args(task_type, output_dir):
    return argparse.Namespace(
        model_id='org/model',
        dataset_id='org/dataset',
        task_type=task_type,
        epochs=1,
        batch_size=2,
        learning_rate=2e-5,
        max_steps=None,
        validation_split=0,
        max_samples=1000,
        max_time_sec=1800,
        training_method='full',
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules='auto',
        job_id='train_0123456789ab',
        output_dir=output_dir,
    )


@contextlib.contextmanager
def _stub_runtime(transformers_mod, datasets_mod):
    saved = {}
    modules = {
        'torch': types.ModuleType('torch'),
        'datasets': datasets_mod,
        'transformers': transformers_mod,
        'peft': types.ModuleType('peft'),
        'accelerate': types.ModuleType('accelerate'),
    }
    try:
        for name, mod in modules.items():
            saved[name] = sys.modules.get(name)
            sys.modules[name] = mod
        yield
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


class ResolveAutoclassTests(unittest.TestCase):
    def test_inspection_failure_falls_back_to_task_default(self):
        boom = RuntimeError('inspection boom')
        with mock.patch('hf_loader.model_inspector.inspect', side_effect=boom):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                autoclass, error = training_runner.resolve_autoclass(
                    'org/model', 'text-classification')
        self.assertEqual(autoclass, 'AutoModelForSequenceClassification')
        self.assertIs(error, boom)
        log = buf.getvalue()
        self.assertIn('inspection boom', log)
        self.assertIn('using task fallback', log)
        self.assertIn('fallback autoclass=AutoModelForSequenceClassification', log)

    def test_resolver_failure_falls_back_with_original_error(self):
        boom = RuntimeError('resolver boom')
        with mock.patch('hf_loader.model_inspector.inspect',
                        return_value=types.SimpleNamespace(model_id='org/model')), \
             mock.patch('hf_loader.loader_strategies.resolve_loader',
                        side_effect=boom):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                autoclass, error = training_runner.resolve_autoclass(
                    'org/model', 'text-classification')
        self.assertEqual(autoclass, 'AutoModelForSequenceClassification')
        self.assertIs(error, boom)
        self.assertIn('resolver boom', buf.getvalue())

    def test_fallback_uses_task_default_for_every_supported_task(self):
        expected = {
            'text-generation': 'AutoModelForCausalLM',
            'text-classification': 'AutoModelForSequenceClassification',
            'image-classification': 'AutoModelForImageClassification',
            'token-classification': 'AutoModelForTokenClassification',
        }
        with mock.patch('hf_loader.model_inspector.inspect',
                        side_effect=RuntimeError('boom')):
            for task, cls in expected.items():
                autoclass, error = training_runner.resolve_autoclass(
                    'org/model', task)
                self.assertEqual(autoclass, cls, task)
                self.assertIsNotNone(error, task)

    def test_unknown_task_defaults_to_sequence_classification(self):
        with mock.patch('hf_loader.model_inspector.inspect',
                        side_effect=RuntimeError('boom')):
            autoclass, _ = training_runner.resolve_autoclass(
                'org/model', 'unsupported-task')
        self.assertEqual(autoclass, 'AutoModelForSequenceClassification')

    def test_inspection_success_keeps_detected_class_and_applies_task_override(self):
        plan = types.SimpleNamespace(
            auto_model_class='AutoModelForMaskedLM',
            preprocessor_classes=['AutoTokenizer'],
            trust_remote_code=False,
        )
        with mock.patch('hf_loader.model_inspector.inspect',
                        return_value=types.SimpleNamespace(model_id='org/model')), \
             mock.patch('hf_loader.loader_strategies.resolve_loader',
                        return_value=plan):
            autoclass, error = training_runner.resolve_autoclass(
                'org/model', 'text-classification')
        self.assertEqual(autoclass, 'AutoModelForSequenceClassification')
        self.assertIsNone(error)

    def test_inspection_success_keeps_matching_class_without_override(self):
        plan = types.SimpleNamespace(
            auto_model_class='AutoModelForSequenceClassification',
            preprocessor_classes=['AutoTokenizer'],
            trust_remote_code=False,
        )
        with mock.patch('hf_loader.model_inspector.inspect',
                        return_value=types.SimpleNamespace(model_id='org/model')), \
             mock.patch('hf_loader.loader_strategies.resolve_loader',
                        return_value=plan):
            autoclass, error = training_runner.resolve_autoclass(
                'org/model', 'text-classification')
        self.assertEqual(autoclass, 'AutoModelForSequenceClassification')
        self.assertIsNone(error)


class LoadModelFallbackTests(unittest.TestCase):
    @staticmethod
    def _fake_transformers(model_cls):
        mod = types.ModuleType('transformers')
        mod.AutoModelForSequenceClassification = model_cls
        return mod

    def test_fallback_success_loads_with_task_default(self):
        calls = {}

        class FakeModel:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls['model_id'] = model_id
                calls['kwargs'] = kwargs
                return cls()

        mod = self._fake_transformers(FakeModel)
        with mock.patch.dict(sys.modules, {'transformers': mod}):
            model = training_runner.load_model(
                'AutoModelForSequenceClassification', 'org/model',
                'text-classification', _FakeDataset(),
                inspection_error=RuntimeError('inspection boom'),
            )
        self.assertIsInstance(model, FakeModel)
        self.assertEqual(calls['model_id'], 'org/model')
        self.assertEqual(calls['kwargs']['num_labels'], 2)
        self.assertFalse(calls['kwargs']['trust_remote_code'])

    def test_fallback_failure_appends_original_inspection_error(self):
        class BrokenModel:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                raise OSError('weights unavailable')

        mod = self._fake_transformers(BrokenModel)
        with mock.patch.dict(sys.modules, {'transformers': mod}):
            with self.assertRaises(RuntimeError) as ctx:
                training_runner.load_model(
                    'AutoModelForSequenceClassification', 'org/model',
                    'text-classification', _FakeDataset(),
                    inspection_error=RuntimeError('inspection boom'),
                )
        msg = str(ctx.exception)
        self.assertIn('weights unavailable', msg)
        self.assertIn('earlier inspection error: inspection boom', msg)


class RunTrainingIntegrationTests(unittest.TestCase):
    def test_inspection_failure_uses_task_default_in_real_run(self):
        calls = {}

        def fake_from_pretrained(model_id, **kwargs):
            calls['model_id'] = model_id
            calls['kwargs'] = kwargs
            raise SystemExit(0)  # stop right after the model is resolved

        fake_transformers = mock.MagicMock()
        fake_transformers.AutoModelForSequenceClassification.from_pretrained = (
            fake_from_pretrained)
        fake_transformers.AutoTokenizer.from_pretrained = mock.MagicMock(
            return_value=_FakeTokenizer())

        fake_datasets = types.ModuleType('datasets')
        fake_datasets.load_dataset = lambda *a, **k: _FakeDataset()

        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            with _stub_runtime(fake_transformers, fake_datasets):
                with mock.patch('hf_loader.model_inspector.inspect',
                                side_effect=RuntimeError('inspection boom')):
                    with contextlib.redirect_stdout(out):
                        with self.assertRaises(SystemExit):
                            training_runner.run_training(
                                _runner_args('text-classification', tmp))

        self.assertEqual(calls.get('model_id'), 'org/model')
        self.assertEqual(calls['kwargs'].get('num_labels'), 2)
        self.assertFalse(calls['kwargs'].get('trust_remote_code'))
        log = out.getvalue()
        self.assertIn('inspection boom', log)
        self.assertIn('fallback autoclass=AutoModelForSequenceClassification', log)


if __name__ == '__main__':
    unittest.main(verbosity=2)