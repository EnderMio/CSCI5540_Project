"""The RTX 4090D plans: that the committed files are what make_4090d_plans.py writes, that they keep the B300 plans'
server names and settings where the cells must line up, and the orderings a session cut short relies on."""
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

spec = importlib.util.spec_from_file_location('make_4090d_plans', ROOT / 'scripts' / 'make_4090d_plans.py')
make_plans = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_plans)

PLANS = ROOT / 'plans' / '4090d'


def committed():
    return {p.stem: json.loads(p.read_text()) for p in sorted(PLANS.glob('*.json'))}


def generate(*args):
    out = Path(tempfile.mkdtemp())
    argv = sys.argv
    sys.argv = ['make_4090d_plans.py', '--out', str(out), *args]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            make_plans.main()
    finally:
        sys.argv = argv
    return {p.stem: json.loads(p.read_text()) for p in sorted(out.glob('*.json'))}


def methods():
    """The SD methods the plans run: all of K unless the plans were regenerated with --skip after the smoke."""
    anchor = {s['method'] for s in committed()['tierA_qwen3-8b-awq_full_auto']['servers']}
    return [m for m in make_plans.K if m in anchor]


def measured(plan):
    return [s for s in plan['servers'] if not s['name'].endswith('_warmup')]


class Committed(unittest.TestCase):
    def test_the_committed_plans_are_what_the_generator_writes(self):
        # after the smoke, the plans may be regenerated with --skip; the methods missing from the anchor plan say which
        skip = ','.join(m for m in make_plans.K if m not in methods())
        written = generate(*(['--skip', skip] if skip else []))
        self.assertEqual(sorted(written), sorted(committed()))
        for name, plan in written.items():
            with self.subTest(plan=name):
                self.assertEqual(plan, committed()[name])

    def test_the_run_order_names_every_plan_once_smoke_first(self):
        self.assertEqual(sorted(make_plans.ORDER), sorted(committed()))
        self.assertEqual(len(make_plans.ORDER), len(set(make_plans.ORDER)))
        self.assertEqual(make_plans.ORDER[0], 'smoke_qwen3-8b-awq')
        self.assertEqual(make_plans.ORDER[1], 'tierA_qwen3-8b-awq_full_auto')  # the target every card runs

    def test_every_awq_plan_runs_before_any_bf16_plan(self):
        # the AWQ part needs 10.5 GB of downloads; Qwen3-8B (16.4 GB) may still be downloading while it runs
        targets = [{s.get('target', committed()[n].get('server_defaults', {}).get('target')) for s in committed()[n]['servers']}
                   for n in make_plans.ORDER]
        self.assertTrue(all(len(t) == 1 for t in targets))
        order = [t.pop() for t in targets]
        self.assertEqual(order, sorted(order, key=lambda t: t != 'qwen3-8b-awq'))
        self.assertEqual(make_plans.ORDER[order.index('qwen3-8b')], 'smoke_qwen3-8b')

    def test_each_smoke_plan_starts_one_target_before_its_tier_a_plans(self):
        for t in make_plans.TARGETS:
            with self.subTest(target=t):
                self.assertEqual({s['target'] for s in committed()[f'smoke_{t}']['servers']}, {t})
                self.assertLess(make_plans.ORDER.index(f'smoke_{t}'), make_plans.ORDER.index(f'tierA_{t}_full_auto'))

    def test_skip_leaves_a_method_out_of_every_plan(self):
        for name, plan in generate('--skip', 'suffix,dflash').items():
            with self.subTest(plan=name):
                self.assertFalse({s['method'] for s in plan['servers']} & {'suffix', 'dflash'})

    def test_skip_rejects_an_unknown_method(self):
        with self.assertRaises(AssertionError):
            generate('--skip', 'medusa')


class Structure(unittest.TestCase):
    def test_every_server_has_a_unique_name_and_a_method(self):
        for name, plan in committed().items():
            with self.subTest(plan=name):
                names = [s['name'] for s in plan['servers']]
                self.assertEqual(len(names), len(set(names)))
                for s in plan['servers']:
                    self.assertIn(s['method'], server.METHODS)

    def test_every_measured_server_has_cells_and_every_warm_up_none(self):
        for name, plan in committed().items():
            for s in plan['servers']:
                with self.subTest(plan=name, server=s['name']):
                    if s['name'].endswith('_warmup'):
                        self.assertFalse(s.get('rates') or s.get('concurrency'))
                    else:
                        self.assertTrue(s.get('rates') or s.get('concurrency'))

    def test_each_warm_up_directly_precedes_its_server_with_the_same_settings(self):
        for name, plan in committed().items():
            if not name.startswith('tierA_'):
                continue
            servers = plan['servers']
            for i in range(0, len(servers), 2):
                warm, meas = servers[i], servers[i + 1]
                with self.subTest(plan=name, server=meas['name']):
                    self.assertEqual(warm['name'], meas['name'] + '_warmup')
                    self.assertEqual({k: v for k, v in warm.items() if k != 'name'},
                                     {k: v for k, v in meas.items() if k not in ('name', 'concurrency')})

    def test_a_tier_a_plan_starts_with_ar_then_every_method_at_its_first_k(self):
        # so a plan cut off by the end of a session still compares every method with AR
        for name, plan in committed().items():
            if not name.startswith('tierA_'):
                continue
            servers = measured(plan)
            methods = list(dict.fromkeys(s['method'] for s in servers[1:]))
            with self.subTest(plan=name):
                self.assertEqual(servers[0]['method'], 'ar')
                self.assertEqual([(s['method'], s['k']) for s in servers[1:1 + len(methods)]],
                                 [(m, make_plans.K[m][0]) for m in methods])

    def test_the_server_names_and_kv_dtypes_match_the_b300_plans(self):
        # bench/speedup.py --ref ar_full / ar_full_fp8 / ar_m8 selects by these suffixes on every card
        b300 = {s['name'] for s in json.loads((ROOT / 'plans/b300/tierA_qwen3-8b_full.json').read_text())['servers']}
        for name, plan in committed().items():
            if not name.startswith('tierA_'):
                continue
            sfx = '_' + name.split('_')[2] + ('_fp8' if name.endswith('_fp8') else '')
            for s in measured(plan):
                with self.subTest(plan=name, server=s['name']):
                    self.assertTrue(s['name'].endswith(sfx))
                    self.assertEqual(s['kv_cache_dtype'], 'fp8' if name.endswith('_fp8') else 'auto')
                    if sfx.startswith('_full'):
                        self.assertIn(s['name'], b300)

    def test_the_full_k_sweep_runs_on_the_full_card_at_the_default_kv_dtype(self):
        for name, plan in committed().items():
            if not name.startswith('tierA_'):
                continue
            ks = {(s['method'], s['k']) for s in measured(plan) if s['method'] != 'ar'}
            every = {(m, k) for m in methods() for k in make_plans.K[m]}
            with self.subTest(plan=name):
                self.assertEqual(ks, every if name.endswith('_full_auto') else {(m, make_plans.K[m][0]) for m in methods()})

    def test_the_8_gib_emulation_shortens_the_context_as_on_the_b300(self):
        b300 = json.loads((ROOT / 'plans/b300/tierA_qwen3-8b-awq_m8.json').read_text())['server_defaults']
        d = committed()['tierA_qwen3-8b-awq_m8_auto']['server_defaults']
        self.assertEqual((d['gpu_mem_gib'], d['max_model_len']), (b300['gpu_mem_gib'], b300['max_model_len']))
        m8 = [s for s in committed()['smoke_qwen3-8b-awq']['servers'] if s['name'].endswith('_m8')]
        self.assertTrue(m8)
        self.assertFalse([s for s in committed()['smoke_qwen3-8b']['servers'] if 'gpu_mem_gib' in s])  # BF16 cannot fit 8 GiB
        for s in m8:
            with self.subTest(server=s['name']):
                self.assertEqual((s['gpu_mem_gib'], s['max_model_len']), (8, 4096))

    def test_the_closed_loop_stops_at_64_and_is_a_subset_of_the_b300_grid(self):
        b300 = json.loads((ROOT / 'plans/b300/tierA_qwen3-8b_full.json').read_text())['servers'][0]['concurrency']
        for name, plan in committed().items():
            for s in plan['servers']:
                if s.get('concurrency'):
                    with self.subTest(plan=name, server=s['name']):
                        self.assertEqual(s['concurrency'], [1, 4, 16, 64])
                        self.assertTrue(set(s['concurrency']) <= set(b300))

    def test_the_smoke_plans_start_every_target_and_method_on_the_full_card(self):
        servers = committed()['smoke_qwen3-8b-awq']['servers'] + committed()['smoke_qwen3-8b']['servers']
        pairs = {(s['target'], s['method']) for s in servers if 'gpu_mem_gib' not in s}
        for t in make_plans.TARGETS:
            for m in ['ar', *methods()]:
                with self.subTest(target=t, method=m):
                    self.assertIn((t, m), pairs)

    def test_the_calib_trace_can_cover_the_highest_rate_for_the_whole_window(self):
        plan = committed()['calib_qwen3-8b-awq']
        n = int(plan['trace'].rsplit('_n', 1)[1])
        self.assertGreaterEqual(n, max(max(s['rates']) for s in plan['servers']) * plan['duration_s'])
        self.assertLessEqual(n, 2832)  # rows in the calib half of InstructCoder's valid.json


class EveryServerBuildsACommand(unittest.TestCase):
    def setUp(self):
        self.real = server.gpu_total_gib
        server.gpu_total_gib = lambda: 23.99  # what a 24 GB card reports

    def tearDown(self):
        server.gpu_total_gib = self.real

    def test_every_server_of_every_plan_resolves_to_a_vllm_command(self):
        for name, plan in committed().items():
            for s in plan['servers']:
                cfg = {**plan.get('server_defaults', {}), **s}
                with self.subTest(plan=name, server=cfg['name']):
                    mem, _ = server.memory_args(cfg.get('gpu_util', 0.85), cfg.get('gpu_mem_gib'),
                                                cfg.get('kv_tokens'), cfg.get('num_gpu_blocks'), cfg.get('block_size'))
                    self.assertLess(mem['gpu_util'], 0.95)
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


if __name__ == '__main__':
    unittest.main()
