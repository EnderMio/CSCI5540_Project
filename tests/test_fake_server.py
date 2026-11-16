"""tests/fake_server.py itself, and the client against it.

The fake server is what makes the pipeline testable without a GPU, so its own accounting has to be right: a run against
it is the only place where the two tau estimates can be made to disagree on purpose.
"""
import json
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import synth
from synth import ROOT, free_port

FAKE = ROOT / 'tests' / 'fake_server.py'
BENCH = ROOT / 'bench'


def missing(module):
    return subprocess.run([sys.executable, '-c', f'import {module}'], capture_output=True).returncode != 0


NO_DEPS = missing('aiohttp') or missing('numpy')


def get(url, timeout=2):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def stream(url, body, timeout=20):
    """Post a streaming chat completion and return its (cumulative token count, content length) events."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    events = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith('data: ') or line == 'data: [DONE]':
                continue
            ev = json.loads(line[6:])
            events.append((ev['usage']['completion_tokens'], len(ev['choices'][0]['delta']['content'])))
    return events


def counters(port):
    out = {}
    for line in get(f'http://127.0.0.1:{port}/metrics').splitlines():
        name, _, value = line.partition(' ')
        out[name.split('{')[0]] = float(value)
    return out


class ServerMixin:
    """Starts a fake server and waits for it; not a TestCase, so its users do not inherit each other's tests."""

    def server(self, *args):
        port = free_port()
        proc = subprocess.Popen([sys.executable, str(FAKE), '--port', str(port), *map(str, args)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def stop():  # kill and reap, so no child is left behind and Popen has nothing to warn about
            proc.kill()
            proc.wait(10)

        self.addCleanup(stop)
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                if json.loads(get(f'http://127.0.0.1:{port}/v1/models'))['data']:
                    return port
            except (urllib.error.URLError, OSError):
                time.sleep(0.1)
        self.fail('the fake server did not come up')


@unittest.skipIf(missing('aiohttp'), 'the fake server needs aiohttp')
class FakeServer(ServerMixin, unittest.TestCase):
    def test_it_streams_the_asked_for_number_of_tokens(self):
        port = self.server('--step-s', 0.005, '--tokens-per-step', 1)
        events = stream(f'http://127.0.0.1:{port}/v1/chat/completions',
                        dict(model='fake-model', messages=[dict(role='user', content='hi')], max_tokens=6, stream=True))
        self.assertEqual([n for n, _ in events], [1, 2, 3, 4, 5, 6])

    def test_several_tokens_per_step_arrive_in_one_chunk(self):
        port = self.server('--step-s', 0.005, '--tokens-per-step', 3)
        events = stream(f'http://127.0.0.1:{port}/v1/chat/completions',
                        dict(model='fake-model', messages=[dict(role='user', content='hi')], max_tokens=9, stream=True))
        self.assertEqual([n for n, _ in events], [3, 6, 9])

    def test_drafting_every_step_makes_the_counters_agree_with_the_stream(self):
        port = self.server('--step-s', 0.005, '--tokens-per-step', 3)
        stream(f'http://127.0.0.1:{port}/v1/chat/completions',
               dict(model='fake-model', messages=[dict(role='user', content='hi')], max_tokens=9, stream=True))
        c = counters(port)
        # 3 steps, 3 drafts, 2 accepted tokens each: 1 + 6 / 3 = 3 tokens per step, as the stream showed
        self.assertEqual(c['vllm:spec_decode_num_drafts_total'], 3)
        self.assertEqual(c['vllm:spec_decode_num_accepted_tokens_total'], 6)
        self.assertEqual(1 + c['vllm:spec_decode_num_accepted_tokens_total'] / c['vllm:spec_decode_num_drafts_total'], 3)

    def test_drafting_every_other_step_makes_the_counters_overstate_the_stream(self):
        # this is the n-gram case: a step whose lookup misses commits one token and proposes nothing
        port = self.server('--step-s', 0.005, '--tokens-per-step', 3, '--draft-every', 2)
        events = stream(f'http://127.0.0.1:{port}/v1/chat/completions',
                        dict(model='fake-model', messages=[dict(role='user', content='hi')], max_tokens=8, stream=True))
        self.assertEqual([n for n, _ in events], [1, 4, 5, 8])  # 1, 3, 1, 3 tokens committed
        c = counters(port)
        self.assertEqual(c['vllm:spec_decode_num_drafts_total'], 2)
        self.assertEqual(c['vllm:spec_decode_num_accepted_tokens_total'], 4)
        tau_metrics = 1 + c['vllm:spec_decode_num_accepted_tokens_total'] / c['vllm:spec_decode_num_drafts_total']
        self.assertEqual(tau_metrics, 3.0)      # what /metrics reports
        self.assertEqual(8 / len(events), 2.0)  # what the stream shows

    def test_it_serves_the_counters_metrics_py_reads(self):
        port = self.server('--step-s', 0.005)
        names = set(counters(port))
        for name in ('vllm:num_requests_running', 'vllm:num_requests_waiting', 'vllm:kv_cache_usage_perc',
                     'vllm:num_preemptions_total', 'vllm:spec_decode_num_drafts_total',
                     'vllm:spec_decode_num_draft_tokens_total', 'vllm:spec_decode_num_accepted_tokens_total'):
            with self.subTest(metric=name):
                self.assertIn(name, names)


@unittest.skipIf(NO_DEPS, 'the client needs aiohttp and numpy')
class ClientAgainstFakeServer(ServerMixin, unittest.TestCase):
    """The end-to-end path a GPU job runs: trace, replay, summary."""

    def trace(self, n=8):
        tmp = Path(tempfile.mkdtemp()) / 'trace'
        tmp.mkdir(parents=True)
        with open(tmp / 'requests.jsonl', 'w') as f:
            for i in range(n):
                f.write(json.dumps(dict(id=i, t_unit=float(i), source_id=str(i), input_tokens=10, stratum=0,
                                        messages=[dict(role='user', content='hi')])) + '\n')
        return tmp

    def bench(self, script, port, *args):
        out = Path(tempfile.mkdtemp()) / 'cell'
        r = subprocess.run([sys.executable, str(BENCH / script), '--trace', str(self.trace()), '--url',
                            f'http://127.0.0.1:{port}', '--max-tokens', '12', '--out', str(out), *map(str, args)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return out, json.loads(r.stdout.strip().splitlines()[-1])

    def test_the_open_loop_client_records_every_request_and_scrapes_the_metrics(self):
        port = self.server('--step-s', 0.005, '--tokens-per-step', 1)
        out, printed = self.bench('client.py', port, '--rate', 8)
        self.assertEqual(printed['errors'], 0)
        self.assertEqual(printed['n'], 8)
        with open(out / 'requests.jsonl') as f:
            recs = [json.loads(l) for l in f]
        self.assertEqual(len(recs), 8)
        self.assertTrue(all(r['completion_tokens'] == 12 for r in recs))
        self.assertTrue((out / 'metrics.jsonl').read_text())

    def test_http_empty_and_unfinished_responses_fail_the_client_but_keep_records(self):
        for failure in ('http', 'empty', 'unfinished'):
            with self.subTest(failure=failure):
                port = self.server('--failure', failure, '--step-s', 0.001)
                out = Path(tempfile.mkdtemp()) / 'cell'
                r = subprocess.run([sys.executable, str(BENCH / 'client.py'), '--trace', str(self.trace(n=1)),
                                    '--url', f'http://127.0.0.1:{port}', '--rate', '2', '--max-tokens', '2',
                                    '--out', str(out)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertEqual(json.loads(r.stdout)['invalid'], 1)
                self.assertTrue((out / 'requests.jsonl').exists())

    def test_the_closed_loop_microbenchmark_measures_the_servers_real_step(self):
        port = self.server('--step-s', 0.02, '--tokens-per-step', 3)
        out, _ = self.bench('microbench.py', port, '--concurrency', 2, '--duration', 4, '--warmup', 1)
        s = json.loads((out / 'summary.json').read_text())
        self.assertAlmostEqual(s['tau_obs'], 3.0, places=2)
        self.assertAlmostEqual(s['step_ms'], 20.0, delta=6.0)  # 20 ms of sleep plus HTTP overhead
        self.assertEqual(s['concurrency'], 2)

    def test_unique_trace_exhaustion_fails_without_replaying_and_keeps_records(self):
        port = self.server('--step-s', 0.001)
        out = Path(tempfile.mkdtemp()) / 'cell'
        r = subprocess.run([sys.executable, str(BENCH / 'microbench.py'), '--trace', str(self.trace(n=5)),
                            '--url', f'http://127.0.0.1:{port}', '--max-tokens', '2', '--concurrency', '2',
                            '--duration', '4', '--warmup', '0', '--no-repeat', '--out', str(out)],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('Trace exhausted', r.stderr)
        records = [json.loads(l) for l in (out / 'requests.jsonl').read_text().splitlines()]
        self.assertEqual(sorted(x['id'] for x in records), list(range(5)))
        summary = json.loads((out / 'summary.json').read_text())
        self.assertFalse(summary['trace_cycle'])
        self.assertGreater(summary['trace_exhausted_workers'], 0)

    def test_a_server_that_drafts_every_other_step_is_measured_from_the_stream(self):
        port = self.server('--step-s', 0.02, '--tokens-per-step', 3, '--draft-every', 2)
        out, _ = self.bench('microbench.py', port, '--concurrency', 2, '--duration', 4, '--warmup', 1)
        s = json.loads((out / 'summary.json').read_text())
        self.assertAlmostEqual(s['tau_obs'], 2.0, places=1)
        self.assertAlmostEqual(s['sd_mean_accept_len'], 3.0, places=1)
        self.assertLess(s['step_ms'], s['step_ms_from_tau'])


if __name__ == '__main__':
    unittest.main()
