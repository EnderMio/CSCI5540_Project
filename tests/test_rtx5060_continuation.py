import json
import sys
import unittest
from synth import ROOT
sys.path.insert(0, str(ROOT / 'scripts'))
from continue_rtx5060 import RATES, selected
from make_rtx5060_plans import make_plans


class Continuation(unittest.TestCase):
    def test_repair_keeps_fp8_and_matching_baseline(self):
        allowed = {('ar', 'fp8', '{}'), ('ngram_gpu', 'fp8', '{}')}
        plan = selected(make_plans(rates=RATES)['online'], allowed, 'fp8')
        self.assertEqual(len(plan['servers']), len(RATES) * 3 * 2)
        self.assertEqual(plan['server_defaults']['kv_cache_dtype'], 'fp8')
        self.assertTrue(plan['stop_on_baseline_failure'])

    def test_suffix_cache_failure_does_not_remove_other_variant(self):
        allowed = {('ar', 'auto', '{}'), ('suffix', 'auto', json.dumps({'suffix_decoding_max_cached_requests': 0}, sort_keys=True))}
        plan = selected(make_plans(rates=RATES)['online'], allowed, 'auto')
        suffix = [c for c in plan['servers'] if c['method'] == 'suffix']
        self.assertEqual(len(suffix), len(RATES) * 3)
        self.assertTrue(all(c['spec_extra']['suffix_decoding_max_cached_requests'] == 0 for c in suffix))

    def test_filter_does_not_mutate_source_or_admit_failed_methods(self):
        source = make_plans(rates=RATES)['online']
        before = json.dumps(source, sort_keys=True)
        plan = selected(source, {('ar', 'auto', '{}')}, 'auto')
        self.assertEqual(json.dumps(source, sort_keys=True), before)
        self.assertEqual({c['method'] for c in plan['servers']}, {'ar'})


if __name__ == '__main__':
    unittest.main()
