"""bench/workload.py: the dataset loaders, the local file readers, and the calib/main split.

main() renders prompts with a tokenizer, so it is not exercised here; the loaders and the split are, since a change in
either silently moves which prompts the study runs on.
"""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import synth

try:
    import workload
except ImportError as exc:  # numpy missing
    workload, REASON = None, str(exc)


def write(name, payload, lines=False):
    p = Path(tempfile.mkdtemp()) / name
    if not lines:
        p.write_text(json.dumps(payload))
        return p
    text = ''.join(json.dumps(r) + '\n' for r in payload)
    opener = gzip.open if name.endswith('.gz') else open
    with opener(p, 'wt') as f:
        f.write(text)
    return p


@unittest.skipIf(workload is None, 'workload needs numpy')
class ReadRows(unittest.TestCase):
    ROWS = [dict(a=1), dict(a=2)]

    def test_a_json_list(self):
        self.assertEqual(workload.read_rows(write('d.json', self.ROWS)), self.ROWS)

    def test_jsonl(self):
        self.assertEqual(workload.read_rows(write('d.jsonl', self.ROWS, lines=True)), self.ROWS)

    def test_gzipped_jsonl(self):
        self.assertEqual(workload.read_rows(write('d.jsonl.gz', self.ROWS, lines=True)), self.ROWS)

    def test_blank_lines_are_skipped(self):
        p = Path(tempfile.mkdtemp()) / 'd.jsonl'
        p.write_text('{"a": 1}\n\n{"a": 2}\n')
        self.assertEqual(workload.read_rows(p), self.ROWS)


@unittest.skipIf(workload is None, 'workload needs numpy')
class Loaders(unittest.TestCase):
    def test_every_loader_in_LOADERS_is_covered_by_this_file(self):
        self.assertEqual(sorted(workload.LOADERS),
                         ['aime', 'gsm8k', 'humaneval', 'instructcoder', 'longbench_v2', 'mtbench', 'speedbench'])

    def test_instructcoder_asks_for_the_edited_code_and_records_the_reference_length(self):
        p = write('ic.json', [dict(instruction='Rename x ', input='x = 1\n', output='y = 1')])
        row, = workload.load_instructcoder(p)
        self.assertEqual(row['source_id'], 'instructcoder-valid-0')
        self.assertEqual(row['messages'][0]['role'], 'user')
        self.assertIn('Rename x', row['messages'][0]['content'])
        self.assertIn('x = 1', row['messages'][0]['content'])
        self.assertEqual(row['reference_chars'], len('y = 1'))

    def test_mtbench_takes_the_first_turn_and_keeps_the_category(self):
        p = write('q.jsonl', [dict(question_id=81, category='writing', turns=['first', 'second'])], lines=True)
        row, = workload.load_mtbench(p)
        self.assertEqual((row['source_id'], row['category']), ('mtbench-81', 'writing'))
        self.assertEqual(row['messages'][0]['content'], 'first')

    def test_humaneval_keeps_the_task_id_so_results_can_be_scored(self):
        p = write('he.jsonl', [dict(task_id='HumanEval/0', prompt='def f(x):\n    """doc"""\n')], lines=True)
        row, = workload.load_humaneval(p)
        self.assertEqual(row['source_id'], 'HumanEval/0')
        self.assertIn('def f(x)', row['messages'][0]['content'])

    def test_gsm8k_asks_for_the_benchmarks_answer_marker(self):
        p = write('g.jsonl', [dict(question='2 + 2?', answer='4')], lines=True)
        row, = workload.load_gsm8k(p)
        self.assertEqual(row['source_id'], 'gsm8k-0')
        self.assertIn('####', row['messages'][0]['content'])

    def test_aime_asks_for_a_boxed_answer_and_falls_back_to_the_row_index(self):
        p = write('a.jsonl', [dict(id='2024-I-1', problem='Find n.'), dict(problem='Find m.')], lines=True)
        first, second = workload.load_aime(p)
        self.assertEqual((first['source_id'], second['source_id']), ('aime-2024-I-1', 'aime-1'))
        self.assertIn(r'\boxed', first['messages'][0]['content'])

    def test_longbench_v2_builds_the_four_choice_prompt_and_keeps_the_length_class(self):
        p = write('lb.json', [dict(_id='abc', context='long text', question='Which?', choice_A='a', choice_B='b',
                                   choice_C='c', choice_D='d', domain='Single-Document QA', length='short')])
        row, = workload.load_longbench_v2(p)
        self.assertEqual((row['source_id'], row['category'], row['length_class']),
                         ('longbench-v2-abc', 'Single-Document QA', 'short'))
        for c in 'ABCD':
            self.assertIn(f'({c})', row['messages'][0]['content'])


PLACEHOLDER = 'FULL BENCHMARK DATA SHOULD BE FETCHED with specdec_bench'


@unittest.skipIf(workload is None, 'workload needs numpy')
class SpeedBench(unittest.TestCase):
    """The loader reads parquet, which pyarrow has no wheel for everywhere, so the rows are handed to it by a stub;
    SpeedBenchParquet below repeats the two cases against a real file wherever pyarrow is installed."""

    def rows(self, rows):
        import sys
        import types
        table = types.SimpleNamespace(to_pylist=lambda: rows)
        parquet = types.ModuleType('pyarrow.parquet')
        parquet.read_table = lambda path: table
        pyarrow = sys.modules.get('pyarrow') or types.ModuleType('pyarrow')
        saved = {k: sys.modules.get(k) for k in ('pyarrow', 'pyarrow.parquet')}
        saved_attr = getattr(pyarrow, 'parquet', None)
        sys.modules['pyarrow'], sys.modules['pyarrow.parquet'] = pyarrow, parquet
        pyarrow.parquet = parquet

        def restore():
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            if saved_attr is None:
                if hasattr(pyarrow, 'parquet'):
                    del pyarrow.parquet
            else:
                pyarrow.parquet = saved_attr

        self.addCleanup(restore)
        return list(workload.load_speedbench('sb.parquet'))

    def test_a_real_row_becomes_a_prompt(self):
        row, = self.rows([dict(question_id='q1', category='code', turns=['write a function', 'and a test'])])
        self.assertEqual((row['source_id'], row['category']), ('q1', 'code'))
        self.assertEqual(row['messages'][0]['content'], 'write a function')  # first turn only

    def test_an_upstream_placeholder_is_flagged_and_never_sent(self):
        # the published parquet ships placeholder rows; sending them would measure nothing
        row, = self.rows([dict(question_id='q2', category='code', turns=[PLACEHOLDER])])
        self.assertTrue(row['placeholder'])
        self.assertNotIn('messages', row)

    def test_placeholders_are_counted_apart_from_usable_rows(self):
        rows = self.rows([dict(question_id='q1', category='code', turns=['real']),
                          dict(question_id='q2', category='code', turns=[PLACEHOLDER])])
        self.assertEqual([bool(r.get('placeholder')) for r in rows], [False, True])


@unittest.skipIf(workload is None, 'workload needs numpy')
class SpeedBenchParquet(unittest.TestCase):
    def rows(self, rows):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest('pyarrow not installed')
        p = Path(tempfile.mkdtemp()) / 'sb.parquet'
        pq.write_table(pa.Table.from_pylist(rows), p)
        return list(workload.load_speedbench(p))

    def test_a_real_parquet_file_is_read(self):
        row, = self.rows([dict(question_id='q1', category='code', turns=['write a function'])])
        self.assertEqual(row['source_id'], 'q1')

    def test_a_placeholder_in_a_real_parquet_file_is_flagged(self):
        row, = self.rows([dict(question_id='q2', category='code', turns=[PLACEHOLDER])])
        self.assertTrue(row['placeholder'])


@unittest.skipIf(workload is None, 'workload needs numpy')
class CalibMainSplit(unittest.TestCase):
    IDS = [f'instructcoder-valid-{i}' for i in range(200)]

    def test_the_split_is_only_ever_calib_or_main(self):
        self.assertEqual({workload.half(i) for i in self.IDS}, {0, 1})

    def test_the_halves_are_disjoint_and_cover_everything(self):
        calib = {i for i in self.IDS if workload.half(i) == 0}
        main = {i for i in self.IDS if workload.half(i) == 1}
        self.assertEqual(calib | main, set(self.IDS))
        self.assertEqual(calib & main, set())

    def test_the_split_is_roughly_even(self):
        calib = sum(1 for i in self.IDS if workload.half(i) == 0)
        self.assertLess(abs(calib - 100), 30)

    def test_the_split_does_not_move_between_runs_or_machines(self):
        # SLOs are fixed on the calib half and read on the main half, so these must stay put
        self.assertEqual([workload.half(f'instructcoder-valid-{i}') for i in range(8)], [1, 0, 0, 0, 0, 0, 1, 0])
        self.assertEqual(workload.half('HumanEval/0'), 0)


@unittest.skipIf(workload is None, 'workload needs numpy')
class Sha256(unittest.TestCase):
    def test_the_digest_is_of_the_file_contents(self):
        import hashlib
        p = Path(tempfile.mkdtemp()) / 'f'
        p.write_bytes(b'abc')
        self.assertEqual(workload.sha256(p), hashlib.sha256(b'abc').hexdigest())


if __name__ == '__main__':
    unittest.main()
