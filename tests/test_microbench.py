"""bench/microbench.py summarize(): committed tokens per engine step and the implied step time.

These lock the measurement the review changed. `tau_obs` and `step_ms` come from the streamed chunks, so they hold for
a method that does not propose a draft on every step; `sd_mean_accept_len` and `step_ms_from_tau` come from the
/metrics acceptance counters, which average only over drafting steps, and are kept only for comparison with the runs
summarized before `tau_obs` existed.
"""
import tempfile
import unittest
from pathlib import Path

import synth
from synth import metrics_samples, request_record, steady_chunks, write_cell

try:
    import microbench
except ImportError as exc:  # numpy or aiohttp missing
    microbench, REASON = None, str(exc)

DRAFTS = 'vllm:spec_decode_num_drafts_total'
ACCEPTED = 'vllm:spec_decode_num_accepted_tokens_total'


@unittest.skipIf(microbench is None, 'microbench needs numpy and aiohttp')
class Summarize(unittest.TestCase):
    """Two requests stream ten chunks each over one second, three tokens per chunk: 60 tokens in 20 request-steps."""

    def cell(self, counters=None, requests=2, n_chunks=10, tokens_per_chunk=3, dt=0.1):
        tmp = Path(tempfile.mkdtemp())
        chunks = steady_chunks(n_chunks, tokens_per_chunk, dt)
        recs = [request_record(i, 0.0, chunks, finished=n_chunks * dt) for i in range(requests)]
        samples = metrics_samples([0.0, 0.5, 1.0], running=float(requests), counters=counters)
        write_cell(tmp, recs, samples)
        self.addCleanup(lambda: None)
        return microbench.summarize(tmp, 0.0, 1.0)

    def test_tau_obs_is_the_tokens_committed_per_streamed_step(self):
        s = self.cell()
        self.assertEqual(s['request_steps'], 20)
        self.assertAlmostEqual(s['tau_obs'], 3.0)
        self.assertAlmostEqual(s['tokens_per_s'], 60.0)

    def test_step_ms_follows_from_the_observed_steps_alone(self):
        # 2 requests x 1 s / 20 request-steps = 100 ms per engine step
        s = self.cell(counters={DRAFTS: 10, ACCEPTED: 20})
        self.assertAlmostEqual(s['running_mean'], 2.0)
        self.assertAlmostEqual(s['step_ms'], 100.0)

    def test_the_two_tau_estimates_agree_when_every_step_proposes_a_draft(self):
        s = self.cell(counters={DRAFTS: 10, ACCEPTED: 20})
        self.assertAlmostEqual(s['sd_mean_accept_len'], 3.0)
        self.assertAlmostEqual(s['step_ms_from_tau'], s['step_ms'])

    def test_a_method_that_drafts_every_other_step_inflates_only_the_metrics_estimate(self):
        # the regression this test exists for: n-gram and suffix propose nothing when their lookup misses, so
        # /metrics averages 20 accepted tokens over 5 drafts and reads tau = 5 where the stream shows 3
        s = self.cell(counters={DRAFTS: 5, ACCEPTED: 20})
        self.assertAlmostEqual(s['tau_obs'], 3.0)
        self.assertAlmostEqual(s['sd_mean_accept_len'], 5.0)
        self.assertAlmostEqual(s['step_ms'], 100.0)
        self.assertAlmostEqual(s['step_ms_from_tau'], 500 / 3)

    def test_ar_commits_one_token_per_step(self):
        s = self.cell(tokens_per_chunk=1)
        self.assertAlmostEqual(s['tau_obs'], 1.0)
        self.assertAlmostEqual(s['step_ms'], 100.0)

    def test_counters_are_read_as_deltas_not_absolute_values(self):
        # metrics_samples starts the counters at 1000; an absolute reading would give a huge tau
        s = self.cell(counters={DRAFTS: 10, ACCEPTED: 20})
        self.assertAlmostEqual(s['sd_mean_accept_len'], 3.0)

    def test_without_metrics_the_step_time_is_absent_but_tau_obs_is_not(self):
        tmp = Path(tempfile.mkdtemp())
        write_cell(tmp, [request_record(0, 0.0, steady_chunks(10, 3, 0.1), finished=1.0)])
        s = microbench.summarize(tmp, 0.0, 1.0)
        self.assertAlmostEqual(s['tau_obs'], 3.0)
        self.assertNotIn('step_ms', s)
        self.assertNotIn('step_ms_from_tau', s)


@unittest.skipIf(microbench is None, 'microbench needs numpy and aiohttp')
class WindowAndChunkEdges(unittest.TestCase):
    def summarize(self, chunks, w0=0.0, w1=1.0, **kw):
        tmp = Path(tempfile.mkdtemp())
        write_cell(tmp, [request_record(0, 0.0, chunks, **kw)])
        return microbench.summarize(tmp, w0, w1)

    def test_chunks_outside_the_window_are_not_counted(self):
        s = self.summarize([(0.5, 2, 8), (1.5, 4, 8)], finished=1.5)
        self.assertEqual(s['request_steps'], 1)
        self.assertAlmostEqual(s['tau_obs'], 2.0)

    def test_a_chunk_without_a_token_count_is_skipped(self):
        s = self.summarize([(0.1, None, 0), (0.2, 3, 12)])
        self.assertEqual(s['request_steps'], 1)
        self.assertAlmostEqual(s['tau_obs'], 3.0)

    def test_a_chunk_that_commits_nothing_is_not_a_step(self):
        # a keep-alive or usage-only chunk repeats the cumulative count; counting it would lower tau and step time
        s = self.summarize([(0.1, 3, 12), (0.15, 3, 0), (0.2, 6, 12)])
        self.assertEqual(s['request_steps'], 2)
        self.assertAlmostEqual(s['tau_obs'], 3.0)

    def test_tokens_before_the_window_set_the_baseline_without_being_counted(self):
        s = self.summarize([(0.1, 5, 20), (0.6, 8, 12)], w0=0.5, w1=1.0)
        self.assertEqual(s['request_steps'], 1)
        self.assertAlmostEqual(s['tau_obs'], 3.0)

    def test_an_empty_window_reports_no_steps_instead_of_dividing_by_zero(self):
        s = self.summarize([(1.5, 3, 12)], w0=0.0, w1=1.0, finished=1.5)
        self.assertEqual(s['request_steps'], 0)
        self.assertIsNone(s['tau_obs'])

    def test_a_failed_request_is_counted_as_an_error(self):
        s = self.summarize([], error='http 500', finish_reason=None)
        self.assertEqual(s['errors'], 1)
        self.assertEqual(s['n_requests_inside'], 0)


if __name__ == '__main__':
    unittest.main()
