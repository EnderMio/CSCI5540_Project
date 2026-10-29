"""bench/speedup.py: which servers a reference is compared with, and where S crosses 1."""
import math
import tempfile
import unittest
from pathlib import Path

import synth
from synth import write_summary

import speedup

FULL = ['ar_full', 'eagle3_k2_full', 'eagle3_k4_full', 'ngram_gpu_k3_full']
FP8 = ['ar_full_fp8', 'eagle3_k2_full_fp8']


class SelectServers(unittest.TestCase):
    """A Tier A plan holds the same methods twice, at BF16 and at FP8 KV; the two sets must not be mixed."""

    def test_a_bf16_reference_excludes_the_fp8_servers(self):
        self.assertEqual(speedup.select_servers(FULL + FP8, 'ar_full'),
                         ['eagle3_k2_full', 'eagle3_k4_full', 'ngram_gpu_k3_full'])

    def test_an_fp8_reference_takes_only_the_fp8_servers(self):
        self.assertEqual(speedup.select_servers(FULL + FP8, 'ar_full_fp8'), ['eagle3_k2_full_fp8'])

    def test_memory_settings_are_kept_apart(self):
        names = ['ar_m22', 'eagle3_k2_m22', 'ar_m80', 'eagle3_k2_m80']
        self.assertEqual(speedup.select_servers(names, 'ar_m22'), ['eagle3_k2_m22'])

    def test_an_unsuffixed_reference_takes_every_other_server(self):
        self.assertEqual(speedup.select_servers(['ar', 'eagle3_k2', 'draft_k2'], 'ar'), ['draft_k2', 'eagle3_k2'])

    def test_an_explicit_list_is_used_as_given(self):
        self.assertEqual(speedup.select_servers(FULL + FP8, 'ar_full', ['eagle3_k2_full_fp8']),
                         ['eagle3_k2_full_fp8'])

    def test_an_explicit_empty_list_compares_nothing(self):
        self.assertEqual(speedup.select_servers(FULL, 'ar_full', []), [])


class Crossover(unittest.TestCase):
    def test_the_crossing_is_interpolated_in_log_concurrency(self):
        b = speedup.crossover([(1, 2.0), (4, 0.5)])
        self.assertAlmostEqual(b, math.exp((2.0 - 1) / (2.0 - 0.5) * math.log(4)))
        self.assertTrue(1 < b < 4)

    def test_a_method_that_never_pays_off_is_marked_below_the_smallest_batch(self):
        self.assertEqual(speedup.crossover([(1, 0.9), (4, 0.8)]), '<1')

    def test_a_method_still_ahead_at_the_largest_batch_is_marked_above_it(self):
        self.assertEqual(speedup.crossover([(1, 2.0), (64, 1.2)]), '>64')

    def test_a_crossing_exactly_at_a_measured_point_is_that_point(self):
        self.assertAlmostEqual(speedup.crossover([(1, 1.0), (4, 0.5)]), 1.0)

    def test_the_first_crossing_is_reported_when_the_curve_dips_and_recovers(self):
        self.assertLess(speedup.crossover([(1, 2.0), (4, 0.5), (16, 1.5)]), 4)

    def test_no_cells_give_no_crossover(self):
        self.assertIsNone(speedup.crossover([]))


class Load(unittest.TestCase):
    def test_cells_are_keyed_by_server_and_concurrency_across_several_run_dirs(self):
        a, b = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        write_summary(a / 'ar_full' / 'conc1', tokens_per_s=100, step_ms=10)
        write_summary(a / 'ar_full' / 'conc16', tokens_per_s=800, step_ms=20)
        write_summary(b / 'eagle3_k2_full' / 'conc1', tokens_per_s=200, step_ms=12, tau_obs=2.4)
        data = speedup.load([a, b])
        self.assertEqual(sorted(data), ['ar_full', 'eagle3_k2_full'])
        self.assertEqual(sorted(data['ar_full']), [1, 16])
        self.assertEqual(data['eagle3_k2_full'][1]['tau_obs'], 2.4)

    def test_a_directory_without_closed_loop_cells_yields_nothing(self):
        tmp = Path(tempfile.mkdtemp())
        (tmp / 'ar_full' / 'rate2').mkdir(parents=True)
        self.assertEqual(speedup.load([tmp]), {})


if __name__ == '__main__':
    unittest.main()
