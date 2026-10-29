"""bench/agreement.py: reading output cells (open and closed loop) and comparing two sets of outputs."""
import tempfile
import unittest
from pathlib import Path

import synth
from synth import request_record, write_cell

try:
    import agreement
except ImportError as exc:  # numpy missing
    agreement, REASON = None, str(exc)


@unittest.skipIf(agreement is None, 'agreement needs numpy')
class Outputs(unittest.TestCase):
    def server(self, cells):
        """cells: {cell directory name: [(id, text, finish_reason, error)]}"""
        sdir = Path(tempfile.mkdtemp())
        for name, rows in cells.items():
            recs = [request_record(i, 0.0, [(1.0, 2, len(t))], text=t, finish_reason=fr, error=err)
                    for i, t, fr, err in rows]
            write_cell(sdir / name, recs)
        return sdir

    def test_open_loop_cells_are_keyed_by_rate(self):
        out = agreement.outputs(self.server({'rate0.5': [(0, 'a', 'stop', None)], 'rate2': [(0, 'b', 'stop', None)]}))
        self.assertEqual(sorted(out), ['0.5', '2'])
        self.assertEqual(out['2'][0], 'b')

    def test_closed_loop_cells_are_read_too(self):
        # the Tier A plans have only conc* cells, so without this nothing could be checked there
        out = agreement.outputs(self.server({'conc1': [(0, 'a', 'stop', None)], 'conc64': [(0, 'b', 'stop', None)]}))
        self.assertEqual(sorted(out, key=float), ['1', '64'])

    def test_both_kinds_of_cell_can_sit_in_one_server_directory(self):
        out = agreement.outputs(self.server({'rate2': [(0, 'a', 'stop', None)], 'conc4': [(0, 'b', 'stop', None)]}))
        self.assertEqual(len(out), 2)

    def test_failed_and_unfinished_requests_are_left_out(self):
        out = agreement.outputs(self.server({'rate1': [(0, 'ok', 'stop', None), (1, 'x', None, None),
                                                       (2, 'y', 'stop', 'timeout'), (3, 'z', 'length', None)]}))
        self.assertEqual(sorted(out['1']), [0, 3])

    def test_a_repeated_request_id_keeps_its_first_output(self):
        # the closed loop replays the trace cyclically, so one id can be served several times in a cell
        sdir = Path(tempfile.mkdtemp())
        recs = [request_record(0, 0.0, [(1.0, 2, 5)], text='first'),
                request_record(0, 2.0, [(3.0, 2, 6)], text='second')]
        write_cell(sdir / 'conc4', recs)
        self.assertEqual(agreement.outputs(sdir)['4'][0], 'first')

    def test_a_cell_directory_without_requests_is_ignored(self):
        sdir = Path(tempfile.mkdtemp())
        (sdir / 'conc4').mkdir(parents=True)
        self.assertEqual(agreement.outputs(sdir), {})


@unittest.skipIf(agreement is None, 'agreement needs numpy')
class Compare(unittest.TestCase):
    def test_identical_outputs_match_exactly(self):
        r = agreement.compare({0: 'abc', 1: 'de'}, {0: 'abc', 1: 'de'})
        self.assertEqual((r['n'], r['exact']), (2, 1.0))
        self.assertIsNone(r['first_diff_median'])

    def test_a_mismatch_is_placed_by_its_first_differing_character(self):
        r = agreement.compare({0: 'abcd'}, {0: 'abcX'})
        self.assertEqual(r['exact'], 0.0)
        self.assertAlmostEqual(r['first_diff_median'], 3 / 4)

    def test_a_difference_at_the_first_token_reads_as_position_zero(self):
        r = agreement.compare({0: 'Xbcd'}, {0: 'abcd'})
        self.assertAlmostEqual(r['first_diff_median'], 0.0)

    def test_a_truncated_output_differs_at_the_end_of_the_shorter_one(self):
        r = agreement.compare({0: 'abc'}, {0: 'abcdef'})
        self.assertAlmostEqual(r['first_diff_median'], 3 / 6)

    def test_only_shared_ids_are_compared(self):
        self.assertEqual(agreement.compare({0: 'a', 1: 'b'}, {1: 'b', 2: 'c'})['n'], 1)

    def test_nothing_in_common_gives_no_result(self):
        self.assertIsNone(agreement.compare({0: 'a'}, {1: 'a'}))


@unittest.skipIf(agreement is None, 'agreement needs numpy')
class Pooled(unittest.TestCase):
    def test_each_id_is_taken_from_the_least_loaded_cell_that_served_it(self):
        a = {'1': {0: 'low'}, '64': {0: 'high', 1: 'only-at-64'}}
        b = {'1': {0: 'low', 1: 'only-at-64'}}
        r = agreement.pooled(a, b)
        self.assertEqual((r['n'], r['exact']), (2, 1.0))

    def test_concurrency_cells_are_ordered_numerically_not_as_text(self):
        # '4' must count as less loaded than '16'; string order would reverse them
        a = {'4': {0: 'from-4'}, '16': {0: 'from-16'}}
        self.assertEqual(agreement.pooled(a, {'1': {0: 'from-4'}})['exact'], 1.0)


if __name__ == '__main__':
    unittest.main()
