"""Protect expensive GPU runs from incomplete stages and misleading exports."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_awq_experiments as runner


class ExperimentGuards(unittest.TestCase):
    def test_incomplete_stage_cannot_advance(self):
        for summary in ({'complete': False, 'passed': 4, 'servers': 4},
                        {'complete': True, 'passed': 3, 'servers': 4}, {}):
            with self.subTest(summary=summary), self.assertRaises(RuntimeError):
                runner.require_complete(summary, 4)

    def test_passed_stage_can_advance(self):
        runner.require_complete({'complete': True, 'passed': 4, 'servers': 4}, 4)

    def test_templates_cover_full_matrix(self):
        runner.validate_plans(*(runner.read(runner.TEMPLATES[k]) for k in ('smoke', 'tierA')))

    def test_mismatched_warmup_rejected(self):
        smoke, tier = (copy.deepcopy(runner.read(runner.TEMPLATES[k])) for k in ('smoke', 'tierA'))
        tier['servers'][0]['kv_cache_dtype'] = 'fp8'
        with self.assertRaises(AssertionError):
            runner.validate_plans(smoke, tier)

    def test_changed_resume_inputs_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'models'):
            runner.check_resume({'models': '/old/models'}, {'models': '/new/models'})

    def test_interrupted_service_repeats_its_warmup(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            attempt = folder / 'attempt'
            attempt.mkdir()
            warm = dict(name='ar_full_warmup', healthy=True, cleanup_ok=True, cells=[])
            failed = dict(name='ar_full', healthy=True, cleanup_ok=True, interrupted=True, cells=[])
            runner.save(folder / 'run_log.json', [warm, failed])
            runner.repeat_incomplete_warmups(folder, attempt)
            self.assertEqual(runner.read(folder / 'run_log.json'), [failed])
            self.assertEqual(runner.read(attempt / 'prior_run_log.json'), [warm, failed])

    def test_prepare_only_never_starts_gpu_or_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'valid.json'
            data.write_text('[]')
            models = root / 'models'
            models.mkdir()
            (models / 'REVISIONS.txt').write_text('test revisions')
            for name in runner.MODEL_NAMES:
                (models / name).mkdir()
                (models / name / 'config.json').write_text('{}')
            out = root / 'out'
            calls = []

            def fake_run(command, **kwargs):
                calls.append(command)
                self.assertEqual(Path(command[1]).name, 'workload.py')
                trace = Path(command[command.index('--out') + 1])
                trace.mkdir()
                runner.save(trace / 'meta.json', {'n': 800})
                (trace / 'requests.jsonl').write_text('{}\n')
                return 0

            argv = ['run_awq_experiments.py', '--out', str(out), '--models', str(models),
                    '--data', str(data), '--cache-root', str(root / 'cache'), '--prepare-only']
            with patch.object(sys, 'argv', argv), patch.object(runner.lifecycle, 'run_foreground', fake_run), \
                    patch.object(runner, 'gpu_preflight', side_effect=AssertionError('GPU must not run')):
                self.assertEqual(runner.main(), 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(runner.read(out / 'status.json')['state'], 'prepared')
            plan = runner.read(out / 'plans/tierA.json')
            self.assertEqual(sum(len(s.get('concurrency', [])) for s in plan['servers']), 70)

    def test_export_preserves_failed_validation_and_kv_pressure(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'plans').mkdir()
            (out / 'tierA/ar_full/conc1').mkdir(parents=True)
            runner.save(out / 'plans/tierA.json', {
                'server_defaults': {'gpu_util': 0.9, 'kv_cache_dtype': 'auto'},
                'servers': [{'name': 'ar_full', 'method': 'ar'}]})
            runner.save(out / 'tierA/run_log.json', [{
                'name': 'ar_full', 'cleanup_ok': True,
                'cells': [{'concurrency': 1, 'returncode': 0, 'validation': {'ok': False, 'n': 5}}]}])
            runner.save(out / 'tierA/ar_full/conc1/summary.json', {
                'concurrency': 1, 'tokens_per_s': 200, 'preemptions': 2})
            rows = runner.export_cells(out)
            self.assertEqual(len(rows), 1)
            self.assertFalse(rows[0]['valid'])
            self.assertIsNone(rows[0]['tokens_per_s_vs_ar'])
            self.assertIn('KV pressure', rows[0]['measurement_caveat'])


if __name__ == '__main__':
    unittest.main()
