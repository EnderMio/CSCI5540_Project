"""Noncycling workers consume all unique requests, and trace exhaustion fails while preserving evidence."""
import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import synth
from synth import ROOT
import microbench
from test_fake_server import ServerMixin


class UniqueWorkers(unittest.IsolatedAsyncioTestCase):
    async def test_shared_iterator_with_uneven_workers_never_skips_or_reuses_requests(self):
        requests = [dict(id=i) for i in range(17)]
        records, seen = [], []
        clock = SimpleNamespace(monotonic=lambda: 0)

        async def fake_request(session, args, request, t0, model):
            seen.append(request['id'])
            # A slow request must not reserve a static stride of unconsumed prompts.
            for _ in range(5 if request['id'] == 0 else 1):
                await asyncio.sleep(0)
            return request

        args = SimpleNamespace(no_repeat=True, concurrency=3)
        shared = iter(requests)
        with patch.object(microbench, 'time', clock), patch.object(microbench.client, 'one_request', fake_request):
            exhausted = await asyncio.gather(*(microbench.worker(None, args, requests, i, 0, 10, 'model', records, shared)
                                               for i in range(3)))
        self.assertEqual(sorted(seen), list(range(17)))
        self.assertEqual(len(records), 17)
        self.assertTrue(all(exhausted))


class Exhaustion(ServerMixin, unittest.TestCase):
    def test_exhaustion_is_nonzero_and_still_saves_requests_and_summary(self):
        port = self.server('--step-s', 0.001)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            trace = path / 'trace'
            trace.mkdir()
            rows = [dict(id=i, t_unit=i, source_id=str(i), input_tokens=10, stratum=0,
                         messages=[dict(role='user', content='hi')]) for i in range(3)]
            (trace / 'requests.jsonl').write_text('\n'.join(map(json.dumps, rows)))
            out = path / 'out'
            result = subprocess.run([sys.executable, str(ROOT / 'bench/microbench.py'), '--trace', str(trace),
                                     '--url', f'http://127.0.0.1:{port}', '--concurrency', '2', '--duration', '2',
                                     '--warmup', '0', '--max-tokens', '2', '--no-repeat', '--out', str(out)],
                                    capture_output=True, text=True, timeout=20)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Trace exhausted', result.stderr)
            summary = json.loads((out / 'summary.json').read_text())
            self.assertFalse(summary['trace_cycle'])
            self.assertEqual(summary['unique_request_ids'], 3)
            self.assertGreater(summary['trace_exhausted_workers'], 0)
            self.assertEqual(len((out / 'requests.jsonl').read_text().splitlines()), 3)


if __name__ == '__main__':
    unittest.main()
