"""bench/steptime.py: the fit recovers the step-time terms, and B* is where the modelled speedup really falls to 1."""
import unittest

import synth  # noqa: F401  (puts bench/ on the path)

try:
    import numpy as np
    import steptime
except ImportError:  # numpy missing
    steptime = None

P = (10.0, 0.02, 0.05)  # a, b, c in ms
DRAFT = {'ngram_gpu_k2_full': 0.2, 'eagle3_k2_full': 1.5, 'draft_k4_full': 6.0}
BS = (1, 4, 16, 64, 256)


def cells(p=P, draft=DRAFT, tau=2.0):
    """Cells generated from the model itself, so a correct fit reproduces it exactly."""
    out = [(b, 0, steptime.predict(p, b, 0), 1.0, 'ar_full') for b in BS]
    for name, d in draft.items():
        k = steptime.draft_length(name)
        out += [(b, k, steptime.predict(p, b, k, d), tau, name) for b in BS]
    return out


def speedup(p, b, k, tau, d):
    return tau * steptime.predict(p, b, 0) / steptime.predict(p, b, k, d)


@unittest.skipIf(steptime is None, 'needs numpy')
class Fit(unittest.TestCase):
    def test_the_shared_terms_and_each_servers_drafting_cost_are_recovered(self):
        p, draft, rmse = steptime.fit(cells())
        np.testing.assert_allclose(p, P, atol=1e-9)
        self.assertEqual(sorted(draft), sorted(DRAFT))
        for name, d in DRAFT.items():
            self.assertAlmostEqual(draft[name], d, places=9)
        self.assertLess(rmse, 1e-9)

    def test_the_reference_has_no_drafting_cost(self):
        _, draft, _ = steptime.fit(cells())
        self.assertNotIn('ar_full', draft)

    def test_a_single_draft_length_cannot_separate_kv_from_compute(self):
        only_ar = [c for c in cells() if c[1] == 0]
        with self.assertRaises(AssertionError):
            steptime.fit(only_ar)

    def test_the_draft_length_is_read_from_the_server_name(self):
        self.assertEqual(steptime.draft_length('ngram_gpu_k8_m22_fp8'), 8)
        self.assertIsNone(steptime.draft_length('ar_full'))


@unittest.skipIf(steptime is None, 'needs numpy')
class Crossover(unittest.TestCase):
    def test_the_speedup_is_exactly_one_at_the_crossover(self):
        # AR pays c B for its one verified token as well; a B* that forgets this lands far from S = 1
        for k, tau, d in ((3, 2.5, 2.0), (2, 2.2, 0.2), (8, 4.0, 6.0)):
            b = steptime.crossover(P, k, tau, d)
            self.assertGreater(b, 1)
            self.assertAlmostEqual(speedup(P, b, k, tau, d), 1.0, places=9)

    def test_sd_behind_at_the_smallest_batch_never_pays_off(self):
        self.assertIsNone(steptime.crossover(P, 2, 1.05, 5.0))

    def test_sd_whose_large_batch_limit_stays_above_one_always_pays_off(self):
        # memory-bound card: KV dominates the compute term, so tau (b + c) / (b + c (k+1)) > 1
        p = (10.0, 1.0, 0.001)
        self.assertEqual(steptime.crossover(p, 2, 2.0, 0.5), float('inf'))
        self.assertGreater(speedup(p, 1e6, 2, 2.0, 0.5), 1)

    def test_a_card_with_less_compute_crosses_over_earlier(self):
        here = steptime.crossover(P, 3, 2.5, 2.0)
        weak_p, weak_d = steptime.scaled(P, 2.0, bw=1.0, compute=0.5)
        self.assertLess(steptime.crossover(weak_p, 3, 2.5, weak_d), here)

    def test_scaling_divides_the_bandwidth_and_compute_terms_separately(self):
        p, d = steptime.scaled(P, 2.0, bw=2.0, compute=4.0)
        np.testing.assert_allclose(p, (5.0, 0.01, 0.0125))
        self.assertEqual(d, 0.5)


if __name__ == '__main__':
    unittest.main()
