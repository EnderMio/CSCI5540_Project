import sys
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import synth
from synth import ROOT

sys.path.insert(0, str(ROOT / 'scripts'))
import retest_h200


class RetestPlans(unittest.TestCase):
    def test_lifecycle_is_ar_dflash_ar_with_distinct_output_directories(self):
        p = retest_h200.build_plans('lifecycle', retest_h200.plans.TARGETS)['lifecycle']
        self.assertEqual([s['method'] for s in p['servers']], ['ar', 'dflash', 'ar'])
        self.assertEqual(len({s['name'] for s in p['servers']}), 3)
        self.assertTrue(all('gpu_mem_gib' not in s for s in p['servers']))

    def test_all_runs_full_card_before_ceilings_and_m8(self):
        ps = retest_h200.build_plans('all', retest_h200.plans.TARGETS)
        self.assertEqual(list(ps), ['lifecycle', 'full_qwen3-8b-awq', 'full_qwen3-8b', 'full_qwen3-32b',
                                    'fp8_qwen3-8b-awq_flashinfer', 'fp8_qwen3-8b', 'fp8_qwen3-32b',
                                    'ceilings_qwen3-8b', 'ceilings_qwen3-32b', 'm8_qwen3-8b-awq'])
        self.assertEqual(sum(len(p['servers']) for p in ps.values()), 45)
        for name, p in ps.items():
            if name.startswith('full_'):
                self.assertTrue(all('gpu_mem_gib' not in s and 'extra_args' not in s for s in p['servers']))
                self.assertTrue(all(s.get('kv_cache_dtype', 'auto') == 'auto' for s in p['servers']))
                self.assertEqual(p['server_defaults'], dict(gpu_util=0.9, max_model_len=8192))

    def test_awq_fp8_has_paired_flashinfer_controls_and_preserves_activation_dtype(self):
        ps = retest_h200.build_plans('fp8', ['qwen3-8b-awq'])
        self.assertEqual(list(ps), ['fp8_qwen3-8b-awq_flashinfer'])
        servers = next(iter(ps.values()))['servers']
        self.assertEqual([(s['method'], s['kv_cache_dtype']) for s in servers],
                         [('ar', 'auto'), ('ar', 'fp8'), ('eagle3', 'auto'), ('eagle3', 'fp8')])
        for s in servers:
            self.assertEqual(s['extra_args'], ['--attention-backend', 'FLASHINFER'])
            self.assertEqual(s.get('dtype', 'auto'), 'auto')
        for control, fp8 in zip(servers[::2], servers[1::2]):
            self.assertEqual({k: v for k, v in control.items() if k not in ('name', 'kv_cache_dtype')},
                             {k: v for k, v in fp8.items() if k not in ('name', 'kv_cache_dtype')})

    def test_bf16_fp8_keeps_default_backend(self):
        for p in retest_h200.build_plans('fp8', ['qwen3-8b', 'qwen3-32b']).values():
            self.assertEqual(len(p['servers']), 2)
            self.assertTrue(all(s['kv_cache_dtype'] == 'fp8' and 'extra_args' not in s for s in p['servers']))

    def test_splitting_full_plan_does_not_invalidate_passed_server_fingerprints(self):
        import run_cells
        # Match the previous full plan, which mixed ordinary and FP8 KV servers.
        old = retest_h200.plans.smoke('qwen3-8b-awq', list(retest_h200.plans.K))
        old['servers'] = [s for s in old['servers'] if 'gpu_mem_gib' not in s]
        for s in old['servers']:
            s.pop('extra_args', None)
        new = retest_h200.build_plans('full', ['qwen3-8b-awq'])['full_qwen3-8b-awq']
        self.assertEqual(len(new['servers']), 6)
        for s in new['servers']:
            previous = next(v for v in old['servers'] if v['name'] == s['name'])
            self.assertEqual(run_cells.fingerprint(old, previous, '/models'), run_cells.fingerprint(new, s, '/models'))

    def test_m8_tunes_scheduler_but_preserves_budget_and_keeps_all_methods(self):
        ps = retest_h200.build_plans('m8', ['qwen3-8b-awq'])
        p = ps['m8_qwen3-8b-awq']
        self.assertFalse(p['stop_on_baseline_failure'])
        self.assertEqual({s['method'] for s in p['servers']}, {'ar', 'eagle3', 'draft', 'ngram_gpu', 'dflash', 'suffix'})
        for s in p['servers']:
            self.assertEqual((s['gpu_mem_gib'], s['max_model_len'], s['max_num_seqs']), (8, 4096, 64))
            self.assertEqual(s['extra_args'], ['--max-num-batched-tokens', '2048'])

    def test_eager_diagnostic_has_distinct_name_and_does_not_modify_regular_plans(self):
        ps = retest_h200.build_plans('m8', ['qwen3-8b-awq'], eager=True)
        self.assertIn('m8_qwen3-8b-awq_eager', ps)
        self.assertTrue(all('--enforce-eager' in s['extra_args'] for s in next(iter(ps.values()))['servers']))
        regular = retest_h200.build_plans('m8', ['qwen3-8b-awq'])
        self.assertTrue(all('--enforce-eager' not in s['extra_args'] for s in next(iter(regular.values()))['servers']))


class IndependentStages(unittest.TestCase):
    def test_configuration_failure_continues_but_does_not_report_overall_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            commands = [('fp8_awq', ['fp8_awq']), ('full_bf16', ['full_bf16'])]
            seen = []
            def run(cmd, **kw):
                name = cmd[0]
                seen.append(name)
                (out / name).mkdir()
                failed = name == 'fp8_awq'
                (out / name / 'summary.json').write_text(json.dumps(dict(complete=not failed,
                         blocked='baseline_or_cell_failed' if failed else None)))
                (out / name / 'run_log.json').write_text(json.dumps([dict(cleanup_ok=True,
                         failure=dict(kind='startup_failed') if failed else None)]))
                return 1 if failed else 0
            with patch.object(retest_h200.lifecycle, 'run_foreground', side_effect=run), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = retest_h200.execute_plans(commands, out, {'lifecycle': {'returncode': 0}})
            self.assertEqual(rc, 1)
            self.assertEqual(seen, ['fp8_awq', 'full_bf16'])
            summary = json.loads((out / 'retest_summary.json').read_text())
            self.assertEqual(set(summary), {'lifecycle', 'fp8_awq', 'full_bf16'})

    def test_host_cleanup_signal_and_lifecycle_failures_always_stop(self):
        ok = dict(cleanup_ok=True, failure={'kind': 'startup_failed'})
        for name, rc, summary, entry in [
            ('lifecycle', 1, {'blocked': 'baseline_or_cell_failed'}, ok),
            ('fp8', 143, {'blocked': None}, ok),
            ('fp8', 1, {'blocked': 'cleanup_failed'}, dict(ok, cleanup_ok=False)),
            ('fp8', 1, {'blocked': 'gpu_busy'}, dict(ok, failure={'kind': 'gpu_busy'})),
            ('fp8', 1, {'blocked': 'runner_error'}, dict(ok, error='broken runner')),
            ('fp8', 1, None, ok),
            ('fp8', 1, {'complete': True}, ok),
        ]:
            with self.subTest(name=name, rc=rc, summary=summary):
                self.assertFalse(retest_h200.safe_to_continue(name, rc, summary, [entry]))

    def test_stale_summary_cannot_turn_a_runner_error_into_a_configuration_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'fp8').mkdir()
            (out / 'fp8/summary.json').write_text(json.dumps(dict(complete=False, blocked='baseline_or_cell_failed')))
            (out / 'fp8/run_log.json').write_text(json.dumps([dict(cleanup_ok=True)]))
            with patch.object(retest_h200.lifecycle, 'run_foreground', return_value=1) as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = retest_h200.execute_plans([('fp8', []), ('full', [])], out, {})
            self.assertEqual(rc, 1)
            self.assertEqual(run.call_count, 1)


if __name__ == '__main__':
    unittest.main()
