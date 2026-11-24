"""5060 experiment isolation, repeat pairing, context budgets and trace validation, without a GPU."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import synth
from synth import ROOT


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


generator = load('make_rtx5060_plans')
runner = load('run_rtx5060')


class Plans(unittest.TestCase):
    def test_committed_files_match_generator(self):
        for name, plan in generator.make_plans().items():
            self.assertEqual(plan, json.loads((ROOT / 'plans/rtx5060' / (name + '.json')).read_text()))

    def test_every_cell_gets_its_own_server_and_unique_name(self):
        for name, plan in generator.make_plans().items():
            with self.subTest(plan=name):
                names = [s['name'] for s in plan['servers']]
                self.assertEqual(len(names), len(set(names)))
                for s in plan['servers']:
                    self.assertLessEqual(len(s.get('rates', [])) + len(s.get('concurrency', [])), 1)

    def test_offline_repeats_have_matching_ar_and_every_k(self):
        for kv in ('auto', 'fp8'):
            plan = generator.make_plans()['offline_' + kv]
            self.assertFalse(plan['trace_cycle'])
            for rep in (1, 2, 3):
                for b in (1, 4, 16, 64, 256):
                    measured = [s for s in plan['servers'] if s.get('concurrency') == [b]
                                and s['trace'] == f'traces/rtx5060/main_r{rep}']
                    self.assertEqual(measured[0]['method'], 'ar')
                    for m, ks in generator.K.items():
                        self.assertEqual({s.get('k', 0) for s in measured if s['method'] == m}, set(ks))
                    for k in (8, 16):
                        self.assertEqual({s['spec_extra']['suffix_decoding_max_cached_requests'] for s in measured
                                          if s['method'] == 'suffix' and s['k'] == k}, {0, 10000})
                    self.assertTrue(all(s['kv_cache_dtype'] == kv for s in measured))

    def test_warmups_do_not_share_live_state_with_measurement(self):
        for kv in ('auto', 'fp8'):
            servers = generator.make_plans()['offline_' + kv]['servers']
            for warm, measured in zip(servers[::2], servers[1::2]):
                self.assertFalse(warm.get('rates') or warm.get('concurrency'))
                self.assertEqual(warm['name'], measured['name'] + '_warmup')
                self.assertEqual({k: v for k, v in warm.items() if k != 'name'},
                                 {k: v for k, v in measured.items() if k not in ('name', 'concurrency')})

    def test_smoke_tests_all_methods_at_both_kv_types(self):
        plan = generator.make_plans()['smoke']
        self.assertEqual({(s['method'], s['kv_cache_dtype']) for s in plan['servers']},
                         {(m, kv) for m in generator.K for kv in ('auto', 'fp8')})

    def test_selected_methods_and_rates_propagate_to_every_plan(self):
        plans = generator.make_plans(['ar', 'ngram_gpu'], [0.1, 0.3])
        for plan in plans.values():
            self.assertEqual({s['method'] for s in plan['servers']}, {'ar', 'ngram_gpu'})
        for name in ('calibration', 'online'):
            self.assertEqual({r for s in plans[name]['servers'] for r in s['rates']}, {0.1, 0.3})


class TraceValidation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.patch = patch.object(runner, 'ROOT', self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.plan = dict(trace='trace', max_tokens=1024, server_defaults={'max_model_len': 4096},
                         servers=[{'rates': [0.1]}], duration_s=60, min_requests=30)

    def rows(self, n=30, tokens=3072, duplicate=False):
        path = self.root / 'trace/requests.jsonl'
        path.parent.mkdir(exist_ok=True)
        path.write_text('\n'.join(json.dumps(dict(source_id=str(0 if duplicate else i), input_tokens=tokens))
                                  for i in range(n)))

    def test_valid_budget_passes(self):
        self.rows()
        runner.validate_traces(self.plan)

    def test_context_overflow_is_rejected_before_server_start(self):
        self.rows(tokens=3073)
        with self.assertRaisesRegex(ValueError, 'context'):
            runner.validate_traces(self.plan)

    def test_duplicate_source_prompts_are_rejected(self):
        self.rows(duplicate=True)
        with self.assertRaisesRegex(ValueError, 'unique'):
            runner.validate_traces(self.plan)

    def test_short_trace_cannot_silently_shorten_online_cell(self):
        self.rows(n=29)
        with self.assertRaisesRegex(ValueError, 'at least 30'):
            runner.validate_traces(self.plan)


if __name__ == '__main__':
    unittest.main()
