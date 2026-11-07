"""Check bounded GPU-job retries and preservation of the completed comparison."""
from argparse import Namespace
import copy
import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_awq_m8_retest as retest

KV_ERROR = ('To serve at least one request with max seq len (4096), (0.56 GiB KV cache is needed, '
            'which is larger than the available KV cache memory (0.41 GiB).')


class M8RetestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / 'out'
        self.out.mkdir()
        self.manifest, plans = retest.comparison.catalog()
        self.plan = plans[retest.PLAN]
        self.args = Namespace(out=self.out, models=self.root / 'models', data=self.root / 'data',
                              cache_root=self.root / 'cache', resume=False, prepare_only=False,
                              rerun_server=[], port=8010)
        self.record = dict(rounds=[], retries=[])
        self.calls = []

    def result(self, failed=None, detail=KV_ERROR, cleanup=True, blocked='baseline_or_cell_failed'):
        entries = []
        for spec in self.plan['servers']:
            if failed == 'ar_m8_warmup' and entries:
                entries.append(dict(name=spec['name'], skipped='baseline_or_cell_failed'))
                continue
            cells = [dict(concurrency=c, returncode=0, validation={'ok': True})
                     for c in spec.get('concurrency', [])]
            entry = dict(name=spec['name'], healthy=True, cleanup_ok=True, cells=cells)
            if spec['name'] == failed:
                entry.update(healthy=False, cleanup_ok=cleanup, cells=[],
                             failure=dict(kind='startup_failed', detail=detail))
            entries.append(entry)
        folder = self.out / 'runs' / retest.PLAN
        folder.mkdir(parents=True, exist_ok=True)
        retest.save(folder / 'run_log.json', entries)
        retest.save(self.out / 'status.json', dict(
            attempt=f'attempt{len(self.calls)}', state='incomplete' if failed else 'complete', finished=True,
            groups={retest.PLAN: dict(state='incomplete' if failed else 'passed', returncode=int(bool(failed)),
                                     cold_servers={}, summary=dict(failed_cells=[], blocked=blocked if failed else None))}))
        return int(bool(failed))

    def run_with(self, failures, **kwargs):
        def backend(args, manifest, plans):
            self.calls.append(copy.deepcopy(vars(args)))
            # The wrapper must never alter any reference plan parameter to make it fit.
            self.assertEqual(plans, {retest.PLAN: self.plan})
            return self.result(failures[len(self.calls) - 1], **kwargs)
        with patch.object(retest.comparison, 'execute', backend), redirect_stdout(io.StringIO()):
            return retest.execute(self.args, self.manifest, self.plan, self.record)

    def test_kv_warmup_gets_one_resume_with_same_cache_and_preserved_evidence(self):
        self.assertEqual(self.run_with(['ar_m8_warmup', None]), 0)
        self.assertEqual(len(self.calls), 2)
        self.assertFalse(self.calls[0]['resume'])
        self.assertTrue(self.calls[1]['resume'])
        self.assertEqual(self.calls[0]['cache_root'], self.calls[1]['cache_root'])
        saved = retest.read(self.out / 'retest.json')
        self.assertEqual(saved['state'], 'complete')
        self.assertEqual(saved['retries'][0]['services'], ['ar_m8_warmup'])
        self.assertEqual([r['returncode'] for r in saved['rounds']], [1, 0])

    def test_persistent_kv_failure_stops_after_one_retry(self):
        self.assertEqual(self.run_with(['ar_m8_warmup', 'ar_m8_warmup']), 1)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.record['retry_decision'], 'retry_limit_reached')
        entries = retest.read(self.out / 'runs' / retest.PLAN / 'run_log.json')
        self.assertTrue(all(e['skipped'] == 'baseline_or_cell_failed' for e in entries[1:]))

    def test_new_method_can_warm_cache_but_resume_does_not_reset_retry_budget(self):
        self.assertEqual(self.run_with(['ar_m8_warmup', 'ngram_gpu_k2_m8_warmup', None]), 0)
        self.assertEqual(len(self.record['retries']), 2)
        self.calls.clear()
        self.record = retest.read(self.out / 'retest.json')
        self.args.resume = True
        self.assertEqual(self.run_with(['ngram_gpu_k2_m8_warmup']), 1)
        self.assertEqual(len(self.calls), 1)

    def test_other_failures_are_not_retried(self):
        for kwargs in ({'detail': 'CUDA out of memory'}, {'cleanup': False}, {'blocked': 'cleanup_failed'},
                       {'blocked': 'gpu_busy'}, {'blocked': 'runner_error'}):
            with self.subTest(kwargs=kwargs):
                self.calls.clear()
                self.record = dict(rounds=[], retries=[])
                self.assertEqual(self.run_with(['ar_m8_warmup'], **kwargs), 1)
                self.assertEqual(len(self.calls), 1)
                self.assertEqual(self.record['retries'], [])
        self.calls.clear()
        self.assertEqual(self.run_with(['ar_m8']), 1)
        self.assertEqual(len(self.calls), 1)  # Even KV failure in a measured service is not a warm-up retry.

    def test_cell_failure_or_remaining_jit_vetoes_warmup_retry(self):
        self.result('ngram_gpu_k2_m8_warmup')
        path = self.out / 'status.json'
        original = retest.read(path)
        for field, value in (('cold_servers', {'suffix_k8_m8': ['Compiling']}),
                             ('summary', {'failed_cells': ['ar_m8'], 'blocked': 'baseline_or_cell_failed'})):
            with self.subTest(field=field):
                status = copy.deepcopy(original)
                status['groups'][retest.PLAN][field] = value
                retest.save(path, status)
                self.assertEqual(retest.retry_candidates(self.out, self.plan), [])

    def test_cancellation_is_propagated_without_retry(self):
        with patch.object(retest.comparison, 'execute', side_effect=SystemExit(143)) as run:
            with self.assertRaises(SystemExit) as caught:
                retest.execute(self.args, self.manifest, self.plan, self.record)
        self.assertEqual(caught.exception.code, 143)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(retest.read(self.out / 'retest.json')['state'], 'interrupted')

    def test_full_comparison_output_is_rejected_before_mutation(self):
        retest.save(self.out / 'inputs.json', {'plans': ['tierA_qwen3-8b_full_auto', retest.PLAN]})
        retest.save(self.out / 'status.json', {'finished': True, 'valid_cells': 343})
        before = {p.name: p.read_bytes() for p in self.out.iterdir()}
        with patch.object(retest.comparison, 'execute') as run, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                retest.main(['--out', str(self.out), '--resume'])
        self.assertFalse(run.called)
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, before)

    def test_prepare_and_list_never_start_gpu_or_schedule_retries(self):
        def prepare(args, manifest, plans):
            self.assertTrue(args.prepare_only)
            self.assertEqual(list(plans), [retest.PLAN])
            retest.save(args.out / 'status.json', dict(attempt='prepare', state='prepared'))
            return 0
        with patch.object(retest.comparison, 'execute', prepare), redirect_stdout(io.StringIO()):
            new_out = self.root / 'prepared'
            self.assertEqual(retest.main(['--out', str(new_out), '--prepare-only',
                                         '--cache-root', str(self.root / 'cache')]), 0)
        saved = retest.read(new_out / 'retest.json')
        self.assertEqual(saved['state'], 'prepared')
        self.assertIsNone(saved['runtime_cache_root'])  # CPU and ACP users can differ.
        self.assertEqual(saved['retries'], [])
        with patch.object(retest.comparison, 'execute') as run, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(retest.main(['--list']), 0)
            self.assertIn('12 cells', output.getvalue())
            self.assertFalse(run.called)


if __name__ == '__main__':
    unittest.main()
