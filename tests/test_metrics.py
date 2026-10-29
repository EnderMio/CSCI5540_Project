"""bench/metrics.py: per-request latencies, the /metrics series, window deltas, and the run summary."""
import tempfile
import unittest
from pathlib import Path

import synth
from synth import request_record, write_cell

try:
    import metrics
except ImportError as exc:  # numpy missing
    metrics, REASON = None, str(exc)


@unittest.skipIf(metrics is None, 'metrics needs numpy')
class PerRequest(unittest.TestCase):
    def test_latencies_are_measured_from_the_scheduled_arrival_not_the_send_time(self):
        # the client sends at its scheduled time; a late send is queueing the measurement must not hide
        r = request_record(0, scheduled=0.5, sent=0.7, chunks=[(1.0, 2, 8), (1.1, 4, 8), (1.2, 6, 8)])
        p = metrics.per_request(r)
        self.assertAlmostEqual(p['ttft'], 0.5)
        self.assertAlmostEqual(p['send_lag'], 0.2)
        self.assertAlmostEqual(p['e2e'], 0.7)

    def test_tpot_spans_the_tokens_after_the_first(self):
        r = request_record(0, 0.0, [(1.0, 1, 4), (1.1, 2, 4), (1.2, 3, 4)], completion_tokens=3)
        self.assertAlmostEqual(metrics.per_request(r)['tpot'], 0.1)

    def test_a_single_token_output_has_no_tpot(self):
        r = request_record(0, 0.0, [(1.0, 1, 4)], completion_tokens=1)
        self.assertIsNone(metrics.per_request(r)['tpot'])

    def test_tokens_per_chunk_is_the_mean_commit_of_the_streamed_steps(self):
        r = request_record(0, 0.0, [(1.0, 3, 12), (1.1, 6, 12)])
        self.assertAlmostEqual(metrics.per_request(r)['tokens_per_chunk'], 3.0)

    def test_an_error_is_an_outcome_not_a_crash(self):
        p = metrics.per_request(request_record(0, 0.0, [], error='timeout', finish_reason=None))
        self.assertFalse(p['ok'])
        self.assertNotIn('ttft', p)

    def test_a_reply_with_no_content_is_not_ok(self):
        p = metrics.per_request(request_record(0, 0.0, [(1.0, 0, 0)], completion_tokens=0))
        self.assertFalse(p['ok'])

    def test_only_a_finished_reply_is_ok(self):
        for reason, ok in (('stop', True), ('length', True), (None, False), ('abort', False)):
            with self.subTest(finish_reason=reason):
                r = request_record(0, 0.0, [(1.0, 2, 8)], finish_reason=reason)
                self.assertEqual(metrics.per_request(r)['ok'], ok)


@unittest.skipIf(metrics is None, 'metrics needs numpy')
class Series(unittest.TestCase):
    def write(self, rows):
        tmp = Path(tempfile.mkdtemp()) / 'metrics.jsonl'
        import json
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        return tmp

    def test_label_sets_of_one_metric_are_summed(self):
        path = self.write([dict(t=1.0, m={'vllm:x{a="1"}': 2.0, 'vllm:x{a="2"}': 3.0})])
        self.assertEqual(metrics.scalar_series(path)['vllm:x'], [(1.0, 5.0)])

    def test_a_failed_scrape_is_skipped_rather_than_read_as_zero(self):
        path = self.write([dict(t=1.0, m={'vllm:x': 1.0}), dict(t=2.0, error='connection refused'),
                           dict(t=3.0, m={'vllm:x': 4.0})])
        self.assertEqual(metrics.scalar_series(path)['vllm:x'], [(1.0, 1.0), (3.0, 4.0)])

    def test_a_window_delta_is_the_rise_between_the_samples_inside_it(self):
        s = [(0.0, 10.0), (1.0, 12.0), (2.0, 15.0), (3.0, 100.0)]
        self.assertEqual(metrics.window_delta(s, 0.0, 2.0), 5.0)

    def test_a_window_with_fewer_than_two_samples_has_no_delta(self):
        self.assertIsNone(metrics.window_delta([(0.0, 10.0), (9.0, 12.0)], 0.0, 1.0))
        self.assertIsNone(metrics.window_delta([], 0.0, 1.0))


@unittest.skipIf(metrics is None, 'metrics needs numpy')
class Summarize(unittest.TestCase):
    """Six requests arrive one per second; warmup 1 s and cooldown 1 s leave the four scheduled at 1, 2, 3 and 4 s."""

    def run_dir(self, ttft=0.1, tpot=0.01, finish_reason='stop', waiting=(0.0, 0.0, 0.0, 0.0)):
        tmp = Path(tempfile.mkdtemp())
        recs = []
        for i in range(6):
            chunks = [(i + ttft, 1, 4), (i + ttft + tpot, 2, 4), (i + ttft + 2 * tpot, 3, 4)]
            recs.append(request_record(i, float(i), chunks, finish_reason=finish_reason, completion_tokens=3))
        samples = [(1.0 + j, {'vllm:num_requests_running{m="t"}': 2.0, 'vllm:kv_cache_usage_perc{m="t"}': 0.1 * (j + 1),
                              'vllm:num_requests_waiting{m="t"}': w,
                              'vllm:num_preemptions_total{m="t"}': 7.0 + j,
                              'vllm:spec_decode_num_drafts_total{m="t"}': 100.0 + 10 * j,
                              'vllm:spec_decode_num_draft_tokens_total{m="t"}': 100.0 + 30 * j,
                              'vllm:spec_decode_num_accepted_tokens_total{m="t"}': 100.0 + 15 * j})
                   for j, w in enumerate(waiting)]
        write_cell(tmp, recs, samples)
        return tmp

    def test_the_window_excludes_warmup_and_cooldown_arrivals(self):
        s = metrics.summarize(self.run_dir(), 1.0, 1.0, warmup=1.0, cooldown=1.0)
        self.assertEqual(s['window'], [1.0, 4.0])
        self.assertEqual(s['n_window'], 4)

    def test_goodput_counts_only_requests_meeting_both_slos(self):
        s = metrics.summarize(self.run_dir(), slo_ttft=1.0, slo_tpot=1.0, warmup=1.0, cooldown=1.0)
        self.assertEqual(s['n_good'], 4)
        self.assertAlmostEqual(s['goodput_rps'], 4 / 3)
        self.assertAlmostEqual(s['slo_attainment'], 1.0)

    def test_a_ttft_over_the_slo_drops_a_request_from_goodput_but_not_from_the_window(self):
        s = metrics.summarize(self.run_dir(ttft=0.5), slo_ttft=0.2, slo_tpot=1.0, warmup=1.0, cooldown=1.0)
        self.assertEqual((s['n_window'], s['n_ok'], s['n_good']), (4, 4, 0))
        self.assertAlmostEqual(s['slo_attainment'], 0.0)

    def test_unfinished_requests_make_the_cell_unstable(self):
        s = metrics.summarize(self.run_dir(finish_reason=None), 1.0, 1.0, warmup=1.0, cooldown=1.0)
        self.assertEqual(s['unfinished'], 4)
        self.assertTrue(s['unstable'])

    def test_a_growing_wait_queue_makes_the_cell_unstable(self):
        s = metrics.summarize(self.run_dir(waiting=(0.0, 5.0, 10.0, 15.0)), 1.0, 1.0, warmup=1.0, cooldown=1.0)
        self.assertGreater(s['waiting_slope_per_s'], 0.05)
        self.assertTrue(s['unstable'])

    def test_a_steady_queue_is_stable(self):
        s = metrics.summarize(self.run_dir(), 1.0, 1.0, warmup=1.0, cooldown=1.0)
        self.assertAlmostEqual(s['waiting_slope_per_s'], 0.0)
        self.assertFalse(s['unstable'])

    def test_kv_use_preemptions_and_acceptance_come_from_the_window(self):
        s = metrics.summarize(self.run_dir(), 1.0, 1.0, warmup=1.0, cooldown=1.0)
        self.assertAlmostEqual(s['kv_usage_max'], 0.4)
        self.assertEqual(s['preemptions'], 3.0)
        self.assertAlmostEqual(s['sd_mean_accept_len'], 1 + 45 / 30)
        self.assertAlmostEqual(s['sd_acceptance_rate'], 45 / 90)

    def test_an_empty_window_is_refused_instead_of_summarized(self):
        with self.assertRaises(AssertionError):
            metrics.summarize(self.run_dir(), 1.0, 1.0, warmup=10.0, cooldown=1.0)


if __name__ == '__main__':
    unittest.main()
