"""The H200 plans: that the committed files are what make_h200_plans.py writes, that they keep the B300 plans' server
names and memory ceilings where the cells must line up, the orderings a session cut short relies on, and that
scripts/run_h200.sh downloads every model and builds every trace the plans name."""
import contextlib
import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import synth
from synth import ROOT

import server

spec = importlib.util.spec_from_file_location('make_h200_plans', ROOT / 'scripts' / 'make_h200_plans.py')
make_plans = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_plans)

PLANS = ROOT / 'plans' / 'h200'
RUN_SCRIPT = (ROOT / 'scripts' / 'run_h200.sh').read_text()


def committed():
    return {p.stem: json.loads(p.read_text()) for p in sorted(PLANS.glob('*.json'))}


def generate(*args):
    out = Path(tempfile.mkdtemp())
    argv = sys.argv
    sys.argv = ['make_h200_plans.py', '--out', str(out), *args]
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


def target_methods(t, setting='full', kv='auto'):
    return [m for m in methods() if not (m == 'dflash' and t in make_plans.NO_DFLASH)
            and m not in make_plans.INFEASIBLE.get((t, setting, kv), ())]


def measured(plan):
    return [s for s in plan['servers'] if not s['name'].endswith('_warmup')]


def tier_a():
    """(name, target, memory setting, plan) of every Tier A plan."""
    out = []
    for name, plan in committed().items():
        if name.startswith('tierA_'):
            _, target, setting, _ = name.split('_')
            out.append((name, target, setting, plan))
    return out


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
        self.assertEqual(make_plans.ORDER[:2], ['smoke_qwen3-8b-awq', 'tierA_qwen3-8b-awq_full_auto'])  # the anchor every card runs

    def test_every_full_card_sweep_runs_before_fp8_emulation_and_calibration(self):
        core = [i for i, n in enumerate(make_plans.ORDER) if n.startswith('smoke_') or n.endswith('_full_auto')]
        self.assertEqual(core, list(range(len(core))))
        self.assertEqual(len(core), 2 * len(make_plans.TARGETS))
        calib = [i for i, n in enumerate(make_plans.ORDER) if n.startswith('calib_')]
        self.assertEqual(calib, list(range(len(make_plans.ORDER) - len(calib), len(make_plans.ORDER))))

    def test_each_smoke_plan_starts_one_target_before_any_of_its_other_plans(self):
        for t in make_plans.TARGETS:
            with self.subTest(target=t):
                self.assertEqual({s['target'] for s in committed()[f'smoke_{t}']['servers']}, {t})
                own = [i for i, n in enumerate(make_plans.ORDER) if n.split('_')[1] == t]
                self.assertEqual(make_plans.ORDER[own[0]], f'smoke_{t}')

    def test_skip_leaves_a_method_out_of_every_plan(self):
        for name, plan in generate('--skip', 'suffix,dflash').items():
            with self.subTest(plan=name):
                self.assertFalse({s['method'] for s in plan['servers']} & {'suffix', 'dflash'})

    def test_skip_rejects_an_unknown_method(self):
        with self.assertRaises(AssertionError):
            generate('--skip', 'medusa')


class Structure(unittest.TestCase):
    def test_awq_fp8_uses_flashinfer_in_smoke_and_formal_plan(self):
        ps = committed()
        for s in ps['smoke_qwen3-8b-awq']['servers']:
            if s.get('kv_cache_dtype') == 'fp8':
                self.assertEqual(s['extra_args'], ['--attention-backend', 'FLASHINFER'])
        defaults = ps['tierA_qwen3-8b-awq_full_fp8']['server_defaults']
        self.assertEqual(defaults['extra_args'], ['--attention-backend', 'FLASHINFER'])
        self.assertNotIn('dtype', defaults)
        self.assertNotIn('extra_args', ps['tierA_qwen3-8b-awq_full_auto']['server_defaults'])

    def test_only_the_proven_infeasible_combinations_are_left_out(self):
        # AWQ + FP8 KV: FA3 rejects FP16 activations with FP8 KV and the DFlash drafter does not follow
        # --attention-backend. AWQ at 8 GiB: a drafter leaves no KV with CUDA graphs. Everything else stays in.
        self.assertEqual(make_plans.INFEASIBLE, {('qwen3-8b-awq', 'full', 'fp8'): {'dflash'},
                                                 ('qwen3-8b-awq', 'm8', 'auto'): {'eagle3', 'draft', 'dflash'}})
        method_set = lambda name: {s['method'] for s in committed()[name]['servers']}
        self.assertEqual(method_set('tierA_qwen3-8b-awq_full_fp8'), {'ar', 'eagle3', 'ngram_gpu', 'draft', 'suffix'})
        self.assertEqual(method_set('tierA_qwen3-8b-awq_m8_auto'), {'ar', 'ngram_gpu', 'suffix'})
        self.assertIn('dflash', method_set('tierA_qwen3-8b_full_fp8'))
        self.assertIn('dflash', method_set('tierA_qwen3-8b-awq_full_auto'))
        self.assertIn('dflash', method_set('tierA_qwen3-8b-awq_m22_auto'))

    def test_the_smoke_still_probes_every_method_at_8_gib(self):
        # the smoke records feasibility, so the exclusions apply to the Tier A plans only
        at_8 = {s['method'] for s in committed()['smoke_qwen3-8b-awq']['servers'] if s.get('gpu_mem_gib') == 8}
        self.assertEqual(at_8, {'ar', *target_methods('qwen3-8b-awq')})

    def test_leaving_out_a_server_keeps_the_fingerprints_of_the_others(self):
        # resume matches results by fingerprint, which covers the plan without its server list and the server's own
        # entry: dropping the infeasible servers must not make the passed ones rerun
        import run_cells
        for name, extra in [('tierA_qwen3-8b-awq_full_fp8', dict(name='dflash_k8_full_fp8', method='dflash', k=8,
                                                                   kv_cache_dtype='fp8', concurrency=[1])),
                            ('tierA_qwen3-8b-awq_m8_auto', dict(name='eagle3_k2_m8', method='eagle3', k=2,
                                                                  kv_cache_dtype='auto', concurrency=[1]))]:
            plan = committed()[name]
            fuller = dict(plan, servers=plan['servers'] + [extra])
            for s in plan['servers']:
                with self.subTest(plan=name, server=s['name']):
                    self.assertEqual(run_cells.fingerprint(plan, s, '/m'), run_cells.fingerprint(fuller, s, '/m'))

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
        for name, _, _, plan in tier_a():
            servers = plan['servers']
            for i in range(0, len(servers), 2):
                warm, meas = servers[i], servers[i + 1]
                with self.subTest(plan=name, server=meas['name']):
                    self.assertEqual(warm['name'], meas['name'] + '_warmup')
                    self.assertEqual({k: v for k, v in warm.items() if k != 'name'},
                                     {k: v for k, v in meas.items() if k not in ('name', 'concurrency')})

    def test_a_tier_a_plan_starts_with_ar_then_every_method_at_its_first_k(self):
        # so a plan cut off by the end of a session still compares every method with AR
        for name, target, setting, plan in tier_a():
            servers = measured(plan)
            with self.subTest(plan=name):
                self.assertEqual(servers[0]['method'], 'ar')
                ms = target_methods(target, setting, 'fp8' if name.endswith('_fp8') else 'auto')
                self.assertEqual([(s['method'], s['k']) for s in servers[1:1 + len(ms)]], [(m, make_plans.K[m][0]) for m in ms])

    def test_the_server_names_kv_dtypes_and_ceilings_match_the_b300_plan_of_the_same_target_and_memory(self):
        # bench/speedup.py --ref ar_full / ar_full_fp8 / ar_m22 selects by these suffixes on every card, and the H200's
        # emulations are compared with the B300's at the same ceiling
        for name, target, setting, plan in tier_a():
            b300 = json.loads((ROOT / f'plans/b300/tierA_{target}_{setting}.json').read_text())
            sfx = f'_{setting}' + ('_fp8' if name.endswith('_fp8') else '')
            with self.subTest(plan=name):
                d, bd = plan['server_defaults'], b300['server_defaults']
                self.assertEqual((d.get('gpu_mem_gib'), d['max_model_len']), (bd.get('gpu_mem_gib'), bd['max_model_len']))
            for s in measured(plan):
                with self.subTest(plan=name, server=s['name']):
                    self.assertTrue(s['name'].endswith(sfx))
                    self.assertEqual(s['kv_cache_dtype'], 'fp8' if name.endswith('_fp8') else 'auto')
                    self.assertIn(s['name'], {b['name'] for b in b300['servers']})

    def test_the_b300_emulates_the_h200_full_card_budget_at_32b(self):
        # 0.90 of the 140.4 GiB an H200 reports; the B300's qwen3-32b plans must have a ceiling equal to it
        spec = importlib.util.spec_from_file_location('make_b300_plans', ROOT / 'scripts' / 'make_b300_plans.py')
        b300 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(b300)
        budget = make_plans.MEMORY['full']['gpu_util'] * 140.4
        self.assertIn(round(budget), {m.get('gpu_mem_gib') for m in b300.MEMORY['qwen3-32b'].values()})

    def test_the_full_k_sweep_runs_on_the_full_card_at_the_default_kv_dtype(self):
        for name, target, setting, plan in tier_a():
            ks = {(s['method'], s['k']) for s in measured(plan) if s['method'] != 'ar'}
            every = {(m, k) for m in target_methods(target) for k in make_plans.K[m]}
            first = {(m, make_plans.K[m][0]) for m in target_methods(target, setting, 'fp8' if name.endswith('_fp8') else 'auto')}
            with self.subTest(plan=name):
                self.assertEqual(ks, every if name.endswith('_full_auto') else first)

    def test_b_reaches_256_only_on_the_full_card(self):
        b300 = json.loads((ROOT / 'plans/b300/tierA_qwen3-8b_full.json').read_text())['servers'][0]['concurrency']
        for name, _, setting, plan in tier_a():
            for s in measured(plan):
                with self.subTest(plan=name, server=s['name']):
                    self.assertEqual(s['concurrency'], b300 if setting == 'full' else [1, 4, 16, 64])

    def test_no_plan_asks_for_a_dflash_head_that_is_not_registered(self):
        for name, plan in committed().items():
            for s in plan['servers']:
                target = s.get('target', plan.get('server_defaults', {}).get('target'))
                if s['method'] == 'dflash':
                    with self.subTest(plan=name, server=s['name']):
                        self.assertIsNotNone(server.TARGETS[target]['dflash'])

    def test_the_smoke_plans_start_every_target_and_method_on_the_full_card_and_at_the_tightest_ceiling(self):
        for t in make_plans.TARGETS:
            servers = committed()[f'smoke_{t}']['servers']
            em = make_plans.SMOKE_MEMORY[t]
            for m in ['ar', *target_methods(t)]:
                with self.subTest(target=t, method=m):
                    self.assertIn(m, {s['method'] for s in servers if 'gpu_mem_gib' not in s})
                    self.assertIn(m, {s['method'] for s in servers if s.get('gpu_mem_gib') == make_plans.MEMORY[em]['gpu_mem_gib']})
                    self.assertIn(m, {s['method'] for s in measured(committed()[f'tierA_{t}_full_auto'])})

    def test_the_8_gib_emulation_shortens_the_context_as_on_the_b300(self):
        for s in committed()['smoke_qwen3-8b-awq']['servers']:
            if s.get('gpu_mem_gib'):
                with self.subTest(server=s['name']):
                    self.assertEqual((s['gpu_mem_gib'], s['max_model_len']), (8, 4096))

    def test_the_calib_trace_can_cover_the_highest_rate_for_the_whole_window(self):
        for t in make_plans.TARGETS:
            plan = committed()[f'calib_{t}']
            n = int(plan['trace'].rsplit('_n', 1)[1])
            with self.subTest(target=t):
                self.assertGreaterEqual(n, max(max(s['rates']) for s in plan['servers']) * plan['duration_s'])
                self.assertLessEqual(n, 2832)  # rows in the calib half of InstructCoder's valid.json


class TheRunScriptCoversThePlans(unittest.TestCase):
    def test_every_trace_a_plan_reads_is_built_by_the_traces_step(self):
        built = set(re.findall(r'^\s*build (\S+)', RUN_SCRIPT, re.M))
        for name, plan in committed().items():
            with self.subTest(plan=name):
                self.assertIn(plan['trace'].split('/', 1)[1], built)

    def test_every_model_a_plan_needs_is_downloaded_at_a_pinned_revision(self):
        pinned = dict(re.findall(r"'([\w.-]+/[\w.-]+)': '([0-9a-f]{40})'", RUN_SCRIPT))
        for name, plan in committed().items():
            for s in plan['servers']:
                cfg = {**plan.get('server_defaults', {}), **s}
                t = server.TARGETS[cfg['target']]
                for repo in {t['path'], server.DRAFT if s['method'] == 'draft' else t.get(s['method'])} - {None}:
                    with self.subTest(plan=name, server=s['name'], repo=repo):
                        self.assertIn(repo.replace('--', '/', 1), pinned)

    def test_the_8b_revisions_are_the_4090d_ones(self):
        # the same weights on every card
        other = dict(re.findall(r"'([\w.-]+/[\w.-]+)': '([0-9a-f]{40})'", (ROOT / 'scripts' / 'run_4090d.sh').read_text()))
        mine = dict(re.findall(r"'([\w.-]+/[\w.-]+)': '([0-9a-f]{40})'", RUN_SCRIPT))
        for repo, rev in other.items():
            with self.subTest(repo=repo):
                self.assertEqual(mine[repo], rev)


class EveryServerBuildsACommand(unittest.TestCase):
    def setUp(self):
        self.real = server.gpu_total_gib
        server.gpu_total_gib = lambda: 140.4  # what an H200 reports (143771 MiB)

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
