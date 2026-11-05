import sys
import unittest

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
                                    'ceilings_qwen3-8b', 'ceilings_qwen3-32b', 'm8_qwen3-8b-awq'])
        self.assertEqual(sum(len(p['servers']) for p in ps.values()), 43)
        for name, p in ps.items():
            if name.startswith('full_'):
                self.assertTrue(all('gpu_mem_gib' not in s and 'extra_args' not in s for s in p['servers']))
                self.assertEqual(p['server_defaults'], dict(gpu_util=0.9, max_model_len=8192))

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


if __name__ == '__main__':
    unittest.main()
