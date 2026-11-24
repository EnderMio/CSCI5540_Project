"""Measurement safeguards for the H100 Suffix cache controls (no GPU needed)."""
from argparse import Namespace
import asyncio
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'bench'))
sys.path.insert(0, str(ROOT / 'members/Hetailang'))
import microbench
import run_review_retests as runner
import analyze_review_retests as analyzer


class ReviewRetests(unittest.TestCase):
    def test_dtype_matrix_has_all_four_explicit_controls(self):
        plan = runner.make_plan('dtype-matrix', '/trace')
        self.assertFalse(plan['trace_cycle'])
        self.assertEqual(len(plan['servers']), 4)
        self.assertEqual({(s['target'], s['dtype']) for s in plan['servers']},
                         {(target, dtype) for target in ('qwen3-8b-awq', 'qwen3-8b')
                          for dtype in ('float16', 'bfloat16')})
        self.assertTrue(all(s['method'] == 'dflash' and s['k'] == 8 and s['concurrency'] == [16]
                            for s in plan['servers']))

    def test_fresh_servers_and_paired_ar(self):
        plan = runner.make_plan('suffix', '/trace', repeats=3)
        self.assertFalse(plan['trace_cycle'])
        self.assertEqual(len(plan['servers']), 18)
        for batch in (64, 256):
            for rep in (1, 2, 3):
                cells = [s for s in plan['servers'] if s['concurrency'] == [batch] and s['name'].endswith(f'_r{rep}')]
                self.assertEqual(len(cells), 3)
                self.assertEqual(sum(s['method'] == 'ar' for s in cells), 1)
                self.assertEqual({s['spec_extra']['suffix_decoding_max_cached_requests']
                                  for s in cells if s['method'] == 'suffix'}, {0, 10000})

    def test_no_repeat_shared_stream_stops_before_replaying(self):
        async def run():
            output = []
            async def reply(session, args, row, t0, served):
                await asyncio.sleep(0)
                return {'id': row['id']}
            requests = [{'id': i} for i in range(8)]
            stream = iter(requests)
            with patch.object(microbench.client, 'one_request', reply), patch.object(microbench.time, 'monotonic', return_value=1):
                exhausted = await asyncio.gather(*(microbench.worker(None, Namespace(concurrency=3, no_repeat=True),
                    requests, worker, 0, 60, 'model', output, stream) for worker in range(3)))
            self.assertEqual(sorted(r['id'] for r in output), list(range(8)))
            self.assertEqual(exhausted, [True, True, True])
        asyncio.run(run())

    def test_no_repeat_finishes_normally_at_duration(self):
        async def run():
            with patch.object(microbench.time, 'monotonic', return_value=61):
                exhausted = await microbench.worker(None, Namespace(concurrency=1, no_repeat=True), [], 0, 0, 60, 'model', [])
            self.assertFalse(exhausted)
        asyncio.run(run())

    def test_dtype_comparison_uses_only_prompts_seen_in_all_four_cells(self):
        cells, stats = [], {}
        for index, (target, dtype) in enumerate((
                ('qwen3-8b-awq', 'float16'), ('qwen3-8b-awq', 'bfloat16'),
                ('qwen3-8b', 'float16'), ('qwen3-8b', 'bfloat16'))):
            cells.append(dict(run='matrix', server=str(index), valid=True, target=target, dtype=dtype,
                              method='dflash', k=8, B=16, repeat=1, execution='compiled',
                              trace_sha256='same_trace', trace_assignment='shared_sequential'))
            stats[('matrix', str(index), 16)] = {
                0: dict(tokens=2, steps=1, cap_hit=False),
                1: dict(tokens=4, steps=2, cap_hit=False),
                10 + index: dict(tokens=1000, steps=1, cap_hit=True)}
        rows = analyzer.matched_dtype_prompts(cells, stats)
        self.assertEqual(len(rows), 4)
        self.assertEqual({r['shared_prompts'] for r in rows}, {2})
        self.assertEqual({r['tokens_per_positive_chunk'] for r in rows}, {2})
        self.assertEqual({r['output_cap_hits'] for r in rows}, {0})
        self.assertEqual(len({r['shared_ids_sha256'] for r in rows}), 1)
        # A different trace must never complete a seemingly matched matrix.
        cells[-1]['trace_sha256'] = 'different_trace'
        self.assertEqual(analyzer.matched_dtype_prompts(cells, stats), [])


if __name__ == '__main__':
    unittest.main()
