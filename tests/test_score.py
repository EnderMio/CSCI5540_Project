"""bench/score.py: answer extraction per dataset, the HumanEval harness, and joining outputs to references by id."""
import json
import tempfile
import unittest
from pathlib import Path

import synth  # noqa: F401  (puts bench/ on the path)
from synth import request_record, write_cell

import score

HE_ROW = dict(task_id='HumanEval/0', prompt='def add(x, y):\n    """Sum."""\n', entry_point='add',
              test='def check(f):\n    assert f(2, 3) == 5\n')


def jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return path


class Extract(unittest.TestCase):
    def test_gsm8k_takes_the_number_after_the_answer_marker(self):
        pred, ref = score.gsm8k(dict(answer='work\n#### 1,200'), 'Step 1: 3 * 400 = 1200\n#### 1,200')
        self.assertTrue(score.equal(pred, ref))

    def test_gsm8k_ignores_numbers_written_after_the_answer(self):
        pred, _ = score.gsm8k(dict(answer='#### 18'), '#### 18\n\n(Checked in 2 steps.)')
        self.assertEqual(pred, '18')

    def test_gsm8k_falls_back_to_the_last_number_without_a_marker(self):
        pred, _ = score.gsm8k(dict(answer='#### 7'), 'First 3, then 4, so 7.')
        self.assertTrue(score.equal(pred, '7'))

    def test_gsm8k_with_an_empty_answer_after_the_marker_is_unparsed(self):
        self.assertIsNone(score.gsm8k(dict(answer='#### 7'), 'it is 7 ####')[0])

    def test_aime_takes_the_last_boxed_answer(self):
        self.assertEqual(score.aime(dict(answer=33), r'try \boxed{12}, no: \boxed{33}'), ('33', '33'))

    def test_longbench_reads_the_requested_sentence_or_a_bare_choice(self):
        self.assertEqual(score.longbench_v2(dict(answer='C'), 'The correct answer is (C).')[0], 'C')
        self.assertEqual(score.longbench_v2(dict(answer='B'), 'I pick (B)')[0], 'B')
        self.assertIsNone(score.longbench_v2(dict(answer='B'), 'see point (b) above')[0])  # lower case is prose

    def test_numbers_compare_by_value(self):
        self.assertTrue(score.equal('$1,000.', '1000'))
        self.assertFalse(score.equal('10', '100'))


class HumanEval(unittest.TestCase):
    def test_a_fenced_full_function_passes_its_test(self):
        prog = score.humaneval_program(HE_ROW, '```python\ndef add(x, y):\n    return x + y\n```')
        self.assertTrue(score.passes(prog, timeout=10))

    def test_a_bare_body_is_completed_with_the_prompt(self):
        prog = score.humaneval_program(HE_ROW, '    return x + y\n')
        self.assertTrue(prog.startswith(HE_ROW['prompt']))
        self.assertTrue(score.passes(prog, timeout=10))

    def test_a_wrong_answer_fails(self):
        self.assertFalse(score.passes(score.humaneval_program(HE_ROW, '    return x - y\n'), timeout=10))

    def test_a_program_that_hangs_fails_at_the_timeout(self):
        self.assertFalse(score.passes(score.humaneval_program(HE_ROW, '    while True: pass\n'), timeout=1))


class ScoreCell(unittest.TestCase):
    def setUp(self):
        tmp = Path(tempfile.mkdtemp())
        self.data = jsonl(tmp / 'gsm.jsonl', [dict(question='1+1?', answer='#### 2'), dict(question='2+3?', answer='#### 5')])
        self.refs = score.references('gsm8k', self.data)
        self.ids = {0: 'gsm8k-0', 1: 'gsm8k-1', 2: 'gsm8k-99'}
        self.cell = tmp / 'run' / 'ar' / 'conc1'

    def test_outputs_are_joined_to_references_through_the_trace(self):
        self.assertEqual(sorted(self.refs), ['gsm8k-0', 'gsm8k-1'])
        write_cell(self.cell, [request_record(0, 0.0, [(1.0, 2, 4)], text='#### 2'),
                               request_record(1, 0.0, [(1.0, 2, 4)], text='#### 6'),
                               request_record(2, 0.0, [(1.0, 2, 4)], text='#### 1'),
                               request_record(0, 0.0, [], error='http 500', text='')])
        s = score.score_cell(self.cell, self.ids, self.refs, 'gsm8k')
        self.assertEqual((s['n'], s['scored'], s['correct'], s['unmatched'], s['errors']), (4, 2, 1, 1, 1))
        self.assertEqual(s['accuracy'], 0.5)

    def test_humaneval_is_not_scored_without_execute(self):
        write_cell(self.cell, [request_record(0, 0.0, [(1.0, 2, 4)], text='    return x + y\n')])
        refs, ids = {'HumanEval/0': HE_ROW}, {0: 'HumanEval/0'}
        self.assertIsNone(score.score_cell(self.cell, ids, refs, 'humaneval')['accuracy'])
        self.assertEqual(score.score_cell(self.cell, ids, refs, 'humaneval', execute=True)['accuracy'], 1.0)

    def test_cells_of_both_loops_are_found(self):
        write_cell(self.cell, [request_record(0, 0.0, [(1.0, 2, 4)])])
        write_cell(self.cell.parent / 'rate2', [request_record(0, 0.0, [(1.0, 2, 4)])])
        self.assertEqual([(s, c) for s, c, _ in score.cells([self.cell.parent.parent])], [('ar', 'conc1'), ('ar', 'rate2')])


if __name__ == '__main__':
    unittest.main()
