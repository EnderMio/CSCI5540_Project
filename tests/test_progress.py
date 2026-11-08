"""The progress lines run_cells prints while a plan runs: plan ETA, cell heartbeats and the client heartbeat hook."""
import io
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import synth  # noqa: F401  (puts bench/ on sys.path)
import lifecycle
import run_cells
import server


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class RunClientHeartbeat(unittest.TestCase):
    def test_heartbeat_fires_while_the_client_runs_and_output_is_kept(self):
        beat = Mock()
        r = lifecycle.run_client([sys.executable, '-c', 'import time; time.sleep(0.6); print("out")'],
                                 heartbeat=beat, interval=0.1)
        self.assertEqual((r.returncode, r.stdout), (0, 'out\n'))
        self.assertGreaterEqual(beat.call_count, 2)

    def test_without_heartbeat_it_waits_as_before(self):
        r = lifecycle.run_client([sys.executable, '-c', 'import sys; print("e", file=sys.stderr); sys.exit(3)'])
        self.assertEqual((r.returncode, r.stderr), (3, 'e\n'))


class PlanProgressEstimate(unittest.TestCase):
    def test_defaults_then_observed_durations(self):
        clock = Clock()
        todo = [dict(name='ar_warmup'), dict(name='ar', concurrency=[1, 4]), dict(name='sd', concurrency=[1, 4])]
        p = run_cells.PlanProgress(dict(bench_s=60), todo, now=clock)
        self.assertEqual((p.servers_total, p.cells_total), (3, 4))
        self.assertEqual(p.left(), 4 * 80 + 3 * 180)  # nothing seen yet: the defaults
        p.servers_started, p.servers_done, p.overhead_s = 2, 1, [100.0]
        p.cells_done, p.cell_s = 2, [70.0, 90.0]
        clock.t += 600
        self.assertEqual(p.left(), 2 * 80 + 1 * 100)
        line = p.line()
        self.assertIn('1/3 servers, 2/4 cells, 0:10:00 elapsed, ~0:04:20 left', line)
        self.assertIn('plan 70%', line)

    def test_finished_plan_says_done(self):
        p = run_cells.PlanProgress({}, [dict(name='a', rates=[1])], now=Clock())
        p.servers_started = p.servers_done = p.cells_done = 1
        self.assertTrue(p.line().endswith('done'))


class CellHeartbeat(unittest.TestCase):
    def metrics(self, gen, running=16, kv=0.4, drafts=0.0, accepted=0.0, success=0.0, preempt=0.0):
        return {'vllm:generation_tokens_total': gen, 'vllm:num_requests_running': running,
                'vllm:num_requests_waiting': 0.0, 'vllm:kv_cache_usage_perc': kv,
                'vllm:spec_decode_num_drafts_total': drafts, 'vllm:spec_decode_num_accepted_tokens_total': accepted,
                'vllm:request_success_total': success, 'vllm:num_preemptions_total': preempt}

    def test_closed_loop_phases_rate_and_acceptance(self):
        clock = Clock()
        samples = iter([self.metrics(0), self.metrics(20000, drafts=1000, accepted=1400, preempt=2),
                        self.metrics(30000, running=3, drafts=1500, accepted=2100, preempt=2)])
        m = run_cells.CellMonitor('[2/6] eagle3', 'B=16', 8000, duration=60, warmup=10, now=clock,
                                  scrape=lambda port: next(samples))
        clock.t += 5
        first = m.status()
        self.assertIn('warm-up', first)
        self.assertIn('4000 tok/s', first)
        self.assertIn('accept 2.40', first)
        self.assertIn('2 preemptions', first)
        self.assertIn('KV 40%', first)
        clock.t += 60
        second = m.status()
        self.assertIn('draining', second)
        self.assertIn('running 3', second)
        self.assertIn('167 tok/s', second)  # 10000 tokens over the 60 s since the previous heartbeat

    def test_open_loop_counts_finished_requests(self):
        clock = Clock()
        samples = iter([self.metrics(0, success=5), self.metrics(100, success=35)])
        m = run_cells.CellMonitor('[1/3] ar', 'rate 2', 8000, n_requests=120, now=clock, scrape=lambda port: next(samples))
        clock.t += 20
        self.assertIn('30/120 requests, 20 s', m.status())

    def test_a_silent_server_and_a_broken_scrape_do_not_fail_the_cell(self):
        m = run_cells.CellMonitor('t', 'B=1', 8000, duration=60, now=Clock(), scrape=lambda port: {})
        self.assertIn('not answering', m.status())
        broken = run_cells.CellMonitor('t', 'B=1', 8000, duration=60, now=Clock(), scrape=lambda port: {})
        broken.scrape = Mock(side_effect=RuntimeError('boom'))
        with patch('sys.stderr', new_callable=io.StringIO) as err:
            broken()
        self.assertIn('heartbeat failed: boom', err.getvalue())


class Helpers(unittest.TestCase):
    def test_scrape_sums_labels_and_skips_other_lines(self):
        text = ('# HELP x\n'
                'vllm:request_success_total{finished_reason="stop",model_name="m"} 3.0\n'
                'vllm:request_success_total{finished_reason="length",model_name="m"} 4.0\n'
                'vllm:num_requests_running{engine="0"} 2.0\n'
                'vllm:kv_cache_usage_perc NaN\n')
        opener = Mock()
        opener.open.return_value.read.return_value = text.encode()
        with patch.object(server, 'no_proxy_opener', return_value=opener):
            m = run_cells.scrape_metrics(8000)
        self.assertEqual(m, {'vllm:request_success_total': 7.0, 'vllm:num_requests_running': 2.0})

    def test_scrape_of_a_dead_server_is_empty(self):
        opener = Mock()
        opener.open.side_effect = OSError('refused')
        with patch.object(server, 'no_proxy_opener', return_value=opener):
            self.assertEqual(run_cells.scrape_metrics(8000), {})

    def test_cell_outcome(self):
        ok = subprocess.CompletedProcess([], 0, '{"concurrency": 16, "n": 412, "errors": 0, "tokens_per_s": 1832.4}\n', '')
        self.assertEqual(run_cells.cell_outcome(ok, dict(ok=True)), ', 1832 tok/s, 412 requests')
        bad = subprocess.CompletedProcess([], 0, '{"n": 16, "errors": 0, "invalid": 2}\n', '')
        self.assertIn('INVALID (2 bad of 16 requests)', run_cells.cell_outcome(bad, dict(ok=False, invalid=2, n=16)))
        crashed = subprocess.CompletedProcess([], 1, '', 'Traceback\nValueError: no\n')
        self.assertEqual(run_cells.cell_outcome(crashed, dict(ok=False)), ', EXIT 1: ValueError: no')

    def test_bar_and_hms(self):
        self.assertEqual(run_cells.bar(0.5, 10), '[#####.....]')
        self.assertEqual(run_cells.bar(2, 4), '[####]')
        self.assertEqual(run_cells.hms(3725), '1:02:05')


if __name__ == '__main__':
    unittest.main()
