"""The report-producing scripts, run as a job would run them, on synthetic cells: the tables and files they write.

These cover what unit tests of the helpers cannot: argument handling, the table layout the reports quote, and the
server selection and draft-length rows of speedup.py.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import synth
import run_cells
from synth import ROOT, metrics_samples, request_record, write_cell, write_summary

BENCH = ROOT / 'bench'


def run(script, *args):
    r = subprocess.run([sys.executable, str(BENCH / script), *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, f'{script} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}'
    return r.stdout


def missing(module):
    return subprocess.run([sys.executable, '-c', f'import {module}'], capture_output=True).returncode != 0


NO_NUMPY = missing('numpy')


def closed_loop_run():
    """A Tier A shaped run: AR and two EAGLE-3 draft lengths, at BF16 and at FP8 KV, at two concurrencies."""
    run_dir = Path(tempfile.mkdtemp()) / 'run'
    for sfx, scale in (('_full', 1.0), ('_full_fp8', 1.1)):
        for b in (1, 16):
            write_summary(run_dir / f'ar{sfx}' / f'conc{b}', tokens_per_s=100 * b * scale, step_ms=10.0,
                          tau_obs=1.0, running_mean=float(b))
            write_summary(run_dir / f'eagle3_k2{sfx}' / f'conc{b}', tokens_per_s=200 * b * scale, step_ms=12.5,
                          tau_obs=2.5, running_mean=float(b))
            # k=4 is the better draft length at B=1 and the worse one at B=16
            write_summary(run_dir / f'eagle3_k4{sfx}' / f'conc{b}',
                          tokens_per_s=(250 if b == 1 else 100) * b * scale, step_ms=16.0, tau_obs=4.0,
                          running_mean=float(b))
    return run_dir


def open_loop_run(rates=(1, 2), ttft=(0.1, 0.5)):
    """Two servers replaying the same schedule at two arrival rates."""
    run_dir = Path(tempfile.mkdtemp()) / 'run'
    for name in ('ar', 'eagle3_k2'):
        for rate, t in zip(rates, ttft):
            recs = []
            for i in range(12):
                start = i / rate
                recs.append(request_record(i, start, [(start + t, 1, 4), (start + t + 0.01, 2, 4),
                                                      (start + t + 0.02, 3, 4)], completion_tokens=3,
                                           text=f'out-{i}'))
            samples = metrics_samples([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0], running=2.0,
                                      counters={'vllm:num_preemptions_total': 0})
            write_cell(run_dir / name / f'rate{rate:g}', recs, samples)
    (run_dir / 'run_log.json').write_text(json.dumps(
        [dict(name='ar', healthy=True, capacity=dict(kv_cache_tokens='84,608')),
         dict(name='eagle3_k2', healthy=True, capacity=dict(kv_cache_tokens='76,288'))]))
    return run_dir


@unittest.skipIf(NO_NUMPY, 'needs numpy')
class Speedup(unittest.TestCase):
    def setUp(self):
        self.run_dir = closed_loop_run()  # a fresh copy per test: one of them adds a server

    def test_a_bf16_reference_is_not_held_against_the_fp8_servers(self):
        out = run('speedup.py', self.run_dir, '--ref', 'ar_full')
        self.assertIn('Servers compared: eagle3_k2_full, eagle3_k4_full', out)
        self.assertNotIn('eagle3_k2_full_fp8 |', out)

    def test_an_fp8_reference_compares_the_fp8_servers(self):
        out = run('speedup.py', self.run_dir, '--ref', 'ar_full_fp8')
        self.assertIn('Servers compared: eagle3_k2_full_fp8, eagle3_k4_full_fp8', out)

    def test_the_decomposition_is_printed_per_concurrency(self):
        out = run('speedup.py', self.run_dir, '--ref', 'ar_full')
        self.assertIn('| B=1 | B=16 | B* |', out)
        self.assertIn('2.50 / 1.25 / 2.00 (2.00)', out)  # tau 2.5, c 12.5/10, S 2.0, tokens/s ratio 2.0

    def test_the_draft_length_table_picks_the_best_k_per_concurrency(self):
        out = run('speedup.py', self.run_dir, '--ref', 'ar_full')
        row = next(l for l in out.splitlines() if l.startswith('| eagle3 |'))
        self.assertIn('k=4 (2.50)', row)  # best at B=1
        self.assertIn('k=2 (2.00)', row)  # best at B=16
        self.assertIn('| 2 |', row)       # k=2 is the better single fixed choice

    def test_tau_can_be_read_from_the_metrics_counters_instead(self):
        for b in (1, 16):
            write_summary(self.run_dir / 'ngram_gpu_k3_full' / f'conc{b}', tokens_per_s=120 * b, step_ms=10.0,
                          tau_obs=1.2, sd_mean_accept_len=3.0, running_mean=float(b))
        obs = run('speedup.py', self.run_dir, '--ref', 'ar_full')
        met = run('speedup.py', self.run_dir, '--ref', 'ar_full', '--tau', 'metrics')
        self.assertIn('tau from obs', obs)
        self.assertIn('1.20 / 1.00 / 1.20 (1.20)', obs)
        self.assertIn('3.00 / 1.00 / 3.00 (1.20)', met)  # the inflated reading, kept only for old runs

    def test_the_oracle_row_names_the_best_server_per_concurrency(self):
        out = run('speedup.py', self.run_dir, '--ref', 'ar_full')
        oracle = out.split('Oracle dynamic SD')[1]
        self.assertIn('| 1 | eagle3_k4_full | 2.50 |', oracle)
        self.assertIn('| 16 | eagle3_k2_full | 2.00 |', oracle)

    def test_an_unknown_reference_fails_loudly(self):
        r = subprocess.run([sys.executable, str(BENCH / 'speedup.py'), str(self.run_dir), '--ref', 'nope'],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('no closed-loop cells for nope', r.stderr)

    def test_the_table_can_be_written_to_a_file(self):
        out_file = Path(tempfile.mkdtemp()) / 'speedup.md'
        run('speedup.py', self.run_dir, '--ref', 'ar_full', '--out', out_file)
        self.assertIn('Reference ar_full', out_file.read_text())


@unittest.skipIf(NO_NUMPY, 'needs numpy')
class Steptime(unittest.TestCase):
    def test_the_fit_and_the_crossover_table_are_written(self):
        run_dir = closed_loop_run()
        out_file = Path(tempfile.mkdtemp()) / 'steptime.md'
        out = run('steptime.py', run_dir, '--ref', 'ar_full', '--card', 'small:0.25:0.1', '--out', out_file)
        self.assertIn('| d (eagle3_k2_full) |', out)
        self.assertIn('| d (eagle3_k4_full) |', out)
        self.assertNotIn('_fp8', out)  # same server selection as speedup.py
        self.assertIn('| measured card | small |', out)
        js = json.loads(out_file.with_suffix('.json').read_text())
        self.assertEqual(sorted(js['terms']['d']), ['eagle3_k2_full', 'eagle3_k4_full'])
        self.assertEqual(sorted(js['crossover']), ['eagle3_k2_full@measured card', 'eagle3_k2_full@small',
                                                   'eagle3_k4_full@measured card', 'eagle3_k4_full@small'])


@unittest.skipIf(NO_NUMPY, 'needs numpy')
class Score(unittest.TestCase):
    def test_a_run_is_scored_against_the_dataset_through_its_trace(self):
        tmp = Path(tempfile.mkdtemp())
        data = tmp / 'gsm.jsonl'
        data.write_text(''.join(json.dumps(dict(question=q, answer=f'#### {a}')) + '\n' for q, a in (('1+1?', 2), ('2+3?', 5))))
        (tmp / 'trace').mkdir()
        (tmp / 'trace' / 'requests.jsonl').write_text(
            ''.join(json.dumps(dict(id=i, source_id=f'gsm8k-{i}')) + '\n' for i in range(2)))
        for name, answers in (('ar_full', ('2', '5')), ('eagle3_k2_full_fp8', ('2', '6'))):
            write_cell(tmp / 'run' / name / 'conc1',
                       [request_record(i, 0.0, [(1.0, 2, 4)], text=f'#### {x}') for i, x in enumerate(answers)])
        out = run('score.py', tmp / 'run', '--trace', tmp / 'trace', '--dataset', 'gsm8k', '--data', data)
        self.assertIn('| ar_full | conc1 | 2 | 2 | 2 | 1.000 |', out)
        self.assertIn('| eagle3_k2_full_fp8 | conc1 | 2 | 2 | 1 | 0.500 |', out)


@unittest.skipIf(NO_NUMPY, 'needs numpy')
class Agreement(unittest.TestCase):
    def test_closed_loop_runs_can_be_checked_at_all(self):
        run_dir = Path(tempfile.mkdtemp()) / 'run'
        for name, text in (('ar_full', 'same'), ('eagle3_k2_full', 'same')):
            for b in (1, 16):
                write_cell(run_dir / name / f'conc{b}',
                           [request_record(i, 0.0, [(1.0, 2, 4)], text=text) for i in range(5)])
        out = run('agreement.py', run_dir, '--ref', 'ar_full')
        self.assertIn('| eagle3_k2_full@0 | ar_full@0 |', out)
        self.assertIn('1.000', out)

    def test_a_divergent_server_is_reported_with_where_it_diverges(self):
        run_dir = Path(tempfile.mkdtemp()) / 'run'
        write_cell(run_dir / 'ar_full' / 'conc1', [request_record(i, 0.0, [(1.0, 2, 4)], text='abcd') for i in range(4)])
        write_cell(run_dir / 'sd_full' / 'conc1', [request_record(i, 0.0, [(1.0, 2, 4)], text='abXd') for i in range(4)])
        out = run('agreement.py', run_dir, '--ref', 'ar_full')
        row = next(l for l in out.splitlines() if l.startswith('| sd_full@0 |'))
        self.assertIn('0.000', row)  # nothing matched
        self.assertIn('0.50', row)   # the outputs part halfway through


@unittest.skipIf(NO_NUMPY, 'needs numpy')
class MetricsCalibrateCompare(unittest.TestCase):
    def test_metrics_writes_a_summary_next_to_the_cell(self):
        cell = open_loop_run() / 'ar' / 'rate1'
        out = run('metrics.py', cell, '--slo-ttft', '2', '--slo-tpot', '0.1', '--warmup', '1', '--cooldown', '1')
        s = json.loads((cell / 'summary.json').read_text())
        self.assertEqual(s['slo_ttft'], 2.0)  # the summary records the SLOs it was given
        self.assertGreater(s['goodput_rps'], 0)
        self.assertIn('goodput_rps', out)

    def test_calibrate_derives_the_slos_from_ar_at_the_lowest_rate(self):
        run_dir = open_loop_run()
        out = run('calibrate.py', run_dir, '--warmup', '1', '--cooldown', '1')
        self.assertIn('AR light-load medians at 1 req/s', out)
        slos = json.loads((run_dir / 'calibration.json').read_text())['slos']
        self.assertEqual(sorted(slos), ['loose', 'primary', 'tight'])
        self.assertLess(slos['tight'][0], slos['primary'][0])
        self.assertLess(slos['primary'][0], slos['loose'][0])

    def test_compare_reads_the_calibrated_slos_and_ranks_the_servers(self):
        run_dir = open_loop_run()
        run('calibrate.py', run_dir, '--warmup', '1', '--cooldown', '1')
        out = run('compare.py', '--calib', run_dir / 'calibration.json', run_dir, '--warmup', '1', '--cooldown', '1')
        self.assertIn('| ar | 84,608 |', out)
        self.assertIn('Max sustainable rate', out)
        self.assertIn('Realized arrival rate', out)

    def test_an_unmet_slo_marks_the_cell_and_caps_the_sustainable_rate(self):
        # the second rate of the fixture has a 0.5 s TTFT; a 0.2 s SLO must exclude it
        run_dir = open_loop_run()
        calib = Path(tempfile.mkdtemp()) / 'calibration.json'
        calib.write_text(json.dumps(dict(slos=dict(primary=[0.2, 1.0]))))
        out = run('compare.py', '--calib', calib, run_dir, '--warmup', '1', '--cooldown', '1')
        row = next(l for l in out.splitlines() if l.startswith('| ar |'))
        self.assertIn('*', row)
        self.assertTrue(row.rstrip().endswith('1 |'))


class RunCells(unittest.TestCase):
    def test_servers_left_over_at_the_deadline_are_named_instead_of_silently_dropped(self):
        tmp = Path(tempfile.mkdtemp())
        plan = tmp / 'plan.json'
        plan.write_text(json.dumps(dict(trace='traces/none', servers=[
            dict(name='ar_full', method='ar', concurrency=[1]), dict(name='eagle3_k2_full', method='eagle3', k=2,
                                                                     concurrency=[1])])))
        out = run('run_cells.py', '--plan', plan, '--models', '/models', '--out', tmp / 'out', '--deadline', '1')
        summary = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(summary['ran'], 0)
        self.assertEqual(summary['servers'], 2)
        self.assertEqual(summary['skipped_at_deadline'], ['ar_full', 'eagle3_k2_full'])
        log = json.loads((tmp / 'out' / 'run_log.json').read_text())
        self.assertTrue(all(e['skipped'] == 'deadline' for e in log))

    def test_the_plan_is_copied_into_the_output_so_a_run_records_what_it_ran(self):
        tmp = Path(tempfile.mkdtemp())
        plan = tmp / 'plan.json'
        plan.write_text(json.dumps(dict(trace='traces/none', max_tokens=777,
                                        servers=[dict(name='ar', method='ar', rates=[1])])))
        run('run_cells.py', '--plan', plan, '--models', '/models', '--out', tmp / 'out', '--deadline', '1')
        self.assertEqual(json.loads((tmp / 'out' / 'plan.json').read_text())['max_tokens'], 777)

    def test_resume_keeps_the_finished_servers_and_runs_the_rest(self):
        # an earlier session finished ar_full and its warm-up, had a failed cell on eagle3_k2_full and a server that
        # did not start; only the first two are kept, and the deadline skips the rest instead of starting vLLM
        tmp = Path(tempfile.mkdtemp())
        plan = tmp / 'plan.json'
        names = ['ar_full_warmup', 'ar_full', 'eagle3_k2_full', 'dflash_k8_full', 'draft_k2_full']
        plan.write_text(json.dumps(dict(trace='traces/none', servers=[dict(name=n, method='ar', concurrency=[1]) for n in names])))
        ok = dict(concurrency=1, returncode=0, validation=dict(ok=True))
        (tmp / 'out').mkdir()
        (tmp / 'out' / 'run_log.json').write_text(json.dumps([
            dict(name='ar_full_warmup', healthy=True, cleanup_ok=True, capacity={}, cells=[],
                 fingerprint=run_cells.fingerprint(json.loads(plan.read_text()),
                     json.loads(plan.read_text())['servers'][0], '/models')),
            dict(name='ar_full', healthy=True, cleanup_ok=True, capacity={'kv_cache_tokens': '88,080'}, cells=[ok],
                 fingerprint=run_cells.fingerprint(json.loads(plan.read_text()),
                     json.loads(plan.read_text())['servers'][1], '/models')),
            dict(name='eagle3_k2_full', healthy=True, capacity={}, cells=[ok, dict(concurrency=4, returncode=1)]),
            dict(name='dflash_k8_full', healthy=False, capacity={}, cells=[])]))
        out = run('run_cells.py', '--plan', plan, '--models', '/models', '--out', tmp / 'out', '--deadline', '1', '--resume')
        summary = json.loads(out.strip().splitlines()[-1])
        self.assertEqual((summary['ran'], summary['resumed']), (2, 2))
        self.assertEqual(summary['skipped_at_deadline'], ['eagle3_k2_full', 'dflash_k8_full', 'draft_k2_full'])
        log = json.loads((tmp / 'out' / 'run_log.json').read_text())
        self.assertEqual([e['name'] for e in log], names)
        self.assertEqual(log[1]['capacity'], {'kv_cache_tokens': '88,080'})

    def test_without_resume_an_earlier_log_is_replaced(self):
        tmp = Path(tempfile.mkdtemp())
        plan = tmp / 'plan.json'
        plan.write_text(json.dumps(dict(trace='traces/none', servers=[dict(name='ar_full', method='ar', concurrency=[1])])))
        (tmp / 'out').mkdir()
        (tmp / 'out' / 'run_log.json').write_text(json.dumps([dict(name='ar_full', healthy=True, capacity={}, cells=[])]))
        out = run('run_cells.py', '--plan', plan, '--models', '/models', '--out', tmp / 'out', '--deadline', '1')
        self.assertEqual(json.loads(out.strip().splitlines()[-1])['skipped_at_deadline'], ['ar_full'])


if __name__ == '__main__':
    unittest.main()
