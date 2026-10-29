"""The B300 plans: what make_b300_plans.py writes, that the committed files still match it, and that every server in
every plan produces a vLLM command line. This is the check that used to be a manual dry run before a GPU job."""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import synth
from synth import ROOT

import server

spec = importlib.util.spec_from_file_location('make_b300_plans', ROOT / 'scripts' / 'make_b300_plans.py')
make_plans = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_plans)

PLANS = ROOT / 'plans' / 'b300'


def committed():
    return {p.stem: json.loads(p.read_text()) for p in sorted(PLANS.glob('*.json'))}


class Committed(unittest.TestCase):
    def test_the_committed_plans_are_what_the_generator_writes(self):
        out = Path(tempfile.mkdtemp())
        argv = sys.argv
        sys.argv = ['make_b300_plans.py', '--out', str(out)]
        try:
            with contextlib.redirect_stdout(io.StringIO()):  # the generator reports each plan it writes
                make_plans.main()
        finally:
            sys.argv = argv
        written = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob('*.json'))}
        self.assertEqual(sorted(written), sorted(committed()))
        for name, plan in written.items():
            with self.subTest(plan=name):
                self.assertEqual(plan, committed()[name])

    def test_there_is_one_tier_a_plan_per_target_and_memory_setting_plus_calib_and_smoke(self):
        expected = {'smoke'} | {f'calib_{t}' for t in make_plans.TARGETS} \
            | {f'tierA_{t}_{s}' for t in make_plans.TARGETS for s in make_plans.MEMORY[t]}
        self.assertEqual(set(committed()), expected)


class Structure(unittest.TestCase):
    def test_every_server_has_a_unique_name_and_a_method(self):
        for name, plan in committed().items():
            with self.subTest(plan=name):
                names = [s['name'] for s in plan['servers']]
                self.assertEqual(len(names), len(set(names)))
                for s in plan['servers']:
                    self.assertIn(s['method'], server.METHODS)

    def test_every_server_has_cells_to_run(self):
        for name, plan in committed().items():
            for s in plan['servers']:
                with self.subTest(plan=name, server=s['name']):
                    self.assertTrue(s.get('rates') or s.get('concurrency'))

    def test_the_8_gib_emulation_shortens_the_context_in_the_tier_a_plan_as_in_the_smoke_plan(self):
        # 8 GiB holds the 4-bit weights, the drafter and its KV; the 8192-token default does not fit
        tier_a = committed()['tierA_qwen3-8b-awq_m8']['server_defaults']
        self.assertEqual(tier_a['gpu_mem_gib'], 8)
        self.assertEqual(tier_a['max_model_len'], 4096)
        smoke = [s for s in committed()['smoke']['servers'] if s['name'].endswith('_m8')]
        self.assertTrue(smoke)
        for s in smoke:
            self.assertEqual((s['gpu_mem_gib'], s['max_model_len']), (8, 4096))

    def test_a_tier_a_plan_runs_every_method_at_both_kv_dtypes_against_its_own_ar(self):
        plan = committed()['tierA_qwen3-8b_full']
        names = [s['name'] for s in plan['servers']]
        self.assertIn('ar_full', names)
        self.assertIn('ar_full_fp8', names)
        for s in plan['servers']:
            with self.subTest(server=s['name']):
                self.assertEqual(s['kv_cache_dtype'], 'fp8' if s['name'].endswith('_fp8') else 'auto')

    def test_the_draft_lengths_are_the_ones_the_proposal_fixes(self):
        self.assertEqual(make_plans.K['dflash'], [8, 16])
        self.assertEqual(make_plans.K['eagle3'], [2, 4, 8])
        for s in committed()['tierA_qwen3-8b_full']['servers']:
            if s['method'] in make_plans.K:
                with self.subTest(server=s['name']):
                    self.assertIn(s['k'], make_plans.K[s['method']])

    def test_no_plan_asks_for_a_dflash_head_that_is_not_registered(self):
        for name, plan in committed().items():
            for s in plan['servers']:
                target = s.get('target', plan.get('server_defaults', {}).get('target'))
                if s['method'] == 'dflash':
                    with self.subTest(plan=name, server=s['name']):
                        self.assertIsNotNone(server.TARGETS[target]['dflash'])

    def test_the_smoke_plan_starts_every_target_and_method_once(self):
        plan = committed()['smoke']
        pairs = {(s.get('target'), s['method']) for s in plan['servers']}
        for t in make_plans.TARGETS:
            for m in make_plans.methods(t):
                with self.subTest(target=t, method=m):
                    self.assertIn((t, m), pairs)
            self.assertIn((t, 'ar'), pairs)

    def test_the_calib_trace_can_cover_the_highest_rate_for_the_whole_window(self):
        for t in make_plans.TARGETS:
            plan = committed()[f'calib_{t}']
            top = max(max(s['rates']) for s in plan['servers'])
            with self.subTest(target=t):
                self.assertGreaterEqual(3000, top * plan['duration_s'])  # traces/ic_calib_n3000


class EveryServerBuildsACommand(unittest.TestCase):
    """What used to be a manual dry run: no plan may fail at the point where the job would start its first server."""

    def setUp(self):
        self.real = server.gpu_total_gib
        server.gpu_total_gib = lambda: 268.0

    def tearDown(self):
        server.gpu_total_gib = self.real

    def test_every_server_of_every_plan_resolves_to_a_vllm_command(self):
        n = 0
        for name, plan in committed().items():
            for s in plan['servers']:
                cfg = {**plan.get('server_defaults', {}), **s}
                with self.subTest(plan=name, server=cfg['name']):
                    mem, _ = server.memory_args(cfg.get('gpu_util', 0.85), cfg.get('gpu_mem_gib'),
                                                cfg.get('kv_tokens'), cfg.get('num_gpu_blocks'), cfg.get('block_size'))
                    args, _ = server.build_args(
                        python='py', models='/models', method=cfg['method'], k=cfg.get('k', 3),
                        target=cfg.get('target', 'qwen3-8b'), dtype=cfg.get('dtype', 'auto'),
                        kv_cache_dtype=cfg.get('kv_cache_dtype', 'auto'),
                        prefix_caching=cfg.get('prefix_caching', False), kv_offload_gib=cfg.get('kv_offload_gib'),
                        block_size=cfg.get('block_size'), draft_model=cfg.get('draft_model'),
                        spec_extra=cfg.get('spec_extra'), extra_args=cfg.get('extra_args'),
                        max_model_len=cfg.get('max_model_len', 8192), max_num_seqs=cfg.get('max_num_seqs', 256),
                        port=8000, **mem)
                    self.assertEqual(args[1:3], ['-m', 'vllm.entrypoints.openai.api_server'])
                    n += 1
        self.assertGreater(n, 200)  # the plans are large; this guards against silently reading none of them


if __name__ == '__main__':
    unittest.main()
