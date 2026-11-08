"""Exercise GPU-job failure, resume and reporting behavior without loading a model."""
from argparse import Namespace
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_comparison_experiments as runner


def small_plan():
    return dict(trace='traces/ic_main_n800', max_tokens=1024, bench_s=60, bench_warmup_s=10,
                server_defaults=dict(target='qwen3-8b-awq', gpu_util=.9, max_model_len=8192),
                servers=[dict(name='ar_full_warmup', method='ar'),
                         dict(name='ar_full', method='ar', concurrency=[1])])


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models = self.root / 'models'
        folder = self.models / 'Qwen--Qwen3-8B-AWQ'
        folder.mkdir(parents=True)
        (folder / 'config.json').write_text('{}')
        (folder / 'model.safetensors').write_text('fake weights')
        (self.models / 'REVISIONS.txt').write_text(
            'Qwen/Qwen3-8B-AWQ ' + runner.assets.AWQ_MODELS['Qwen/Qwen3-8B-AWQ'] + '\n')
        self.data = self.root / 'data.json'
        self.data.write_text('[]')
        self.data_patch = patch.object(runner, 'DATA_SHA256', runner.sha256(self.data))
        self.data_patch.start()
        self.addCleanup(self.data_patch.stop)
        self.args = Namespace(out=self.root / 'out', models=self.models, data=self.data,
                              resume=False, prepare_only=False, port=8010, cache_root=self.root / 'cache', rerun_server=[])
        self.commands = []
        self.calls_per_group = {}
        self.fail_group = self.unsafe_group = self.cold_group = None

    def backend(self, command, **kwargs):
        self.commands.append(list(command))
        script = Path(command[1]).name
        output = lambda: Path(command[command.index('--out') + 1])
        if script == 'workload.py':
            folder = output()
            folder.mkdir(parents=True, exist_ok=True)
            runner.save(folder / 'meta.json', {'n': int(command[command.index('--n') + 1])})
            (folder / 'requests.jsonl').write_text('{}\n')
        elif '--preflight-only' in command:
            runner.save(output() / 'environment.json', dict(visible_total_gib=79.647,
                        gpu_configuration=['H100', 'driver', '81559'], python='test', packages={}, torch_cuda='test'))
        elif script == 'run_cells.py':
            folder = output()
            folder.mkdir(parents=True, exist_ok=True)
            plan = runner.read(Path(command[command.index('--plan') + 1]))
            name = folder.name
            self.calls_per_group[name] = self.calls_per_group.get(name, 0) + 1
            failed = name in (self.fail_group, self.unsafe_group)
            entries = []
            for spec in plan['servers']:
                entry = dict(name=spec['name'], healthy=not failed, cleanup_ok=True, failure=None, cells=[])
                directory = folder / spec['name']
                directory.mkdir(exist_ok=True)
                cold = name == self.cold_group and self.calls_per_group[name] == 1 and spec.get('concurrency')
                (directory / 'server.log').write_text('Application startup complete\n' +
                                                     ('flashinfer.jit: Compiling\n' if cold else '') + '[shutdown]\n')
                if not failed:
                    for _, kind, value in runner.expected_cells({'servers': [spec]}):
                        cell = directory / f'{kind}{value:g}'
                        cell.mkdir(exist_ok=True)
                        if kind == 'rate':
                            records = [dict(id=i, stratum=0, scheduled=i, sent=i, finished=i + .04,
                                            chunks=[[i + .02, 1, 1], [i + .03, 2, 1], [i + .04, 3, 1]],
                                            error=None, finish_reason='stop', completion_tokens=3, text='out') for i in range(60)]
                            (cell / 'requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
                            (cell / 'metrics.jsonl').write_text(''.join(json.dumps(dict(t=i, m={
                                'vllm:num_requests_running': 1, 'vllm:kv_cache_usage_perc': .1,
                                'vllm:num_requests_waiting': 0, 'vllm:num_preemptions_total': 0})) + '\n' for i in range(61)))
                        else:
                            (cell / 'requests.jsonl').write_text('{}\n')
                            (cell / 'metrics.jsonl').write_text('{}\n')
                        runner.save(cell / 'summary.json', dict(tokens_per_s=100, errors=0, preemptions=0))
                        entry['cells'].append({('concurrency' if kind == 'conc' else 'rate'): value,
                                               'returncode': 0, 'validation': {'ok': True, 'n': 60 if kind == 'rate' else 1}})
                entries.append(entry)
            runner.save(folder / 'run_log.json', entries)
            runner.save(folder / 'summary.json', dict(complete=not failed, servers=len(entries),
                        passed=0 if failed else len(entries), blocked='cleanup_failed' if name == self.unsafe_group else None))
            return int(failed)
        elif script == 'speedup.py':
            output().write_text('test speedup')
        elif script == 'calibrate.py':
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.returncode
        else:
            raise AssertionError(f'Unexpected command: {command}')
        return 0

    def execute(self, plans):
        with patch.object(runner.lifecycle, 'run_foreground', self.backend), \
                patch.object(runner, 'ensure_idle', return_value=[0]):
            return runner.execute(self.args, {'commit': 'test'}, plans)

    def test_reference_matrix_and_exclusions_are_preserved(self):
        manifest, plans = runner.catalog()
        self.assertEqual(len(plans), 13)
        self.assertEqual(sum(len(runner.expected_cells(p)) for p in plans.values()), 445)
        extra = runner.select(plans, 'extra')
        self.assertNotIn(runner.ANCHOR, extra)
        self.assertEqual(sum(len(runner.expected_cells(p)) for p in extra.values()), 375)
        fp8 = plans['tierA_qwen3-8b-awq_full_fp8']
        self.assertNotIn('dflash', {s['method'] for s in fp8['servers']})
        self.assertEqual(fp8['server_defaults']['extra_args'], ['--attention-backend', 'FLASHINFER'])
        m8 = plans['tierA_qwen3-8b-awq_m8_auto']
        self.assertEqual({s['method'] for s in m8['servers']}, {'ar', 'ngram_gpu', 'suffix'})
        self.assertEqual(m8['server_defaults']['max_num_seqs'], 64)
        for name, reference in plans.items():
            effective = runner.effective_plan(reference, Path('/new/trace'))
            effective['trace'] = reference['trace']
            del effective['server_defaults']['startup_timeout']
            del effective['stop_on_baseline_failure']
            self.assertEqual(effective, reference, name)

    def test_over_capacity_is_recorded_without_launch_or_budget_change(self):
        plan = small_plan()
        plan['server_defaults'].pop('gpu_util')
        plan['server_defaults']['gpu_mem_gib'] = 80
        self.assertEqual(self.execute({'tierA_qwen3-32b_m80_auto': plan}), 0)
        self.assertFalse(self.calls_per_group)
        state = runner.read(self.args.out / 'status.json')
        self.assertEqual(state['state'], 'finished_with_exclusions')
        self.assertFalse(state['complete'])
        self.assertEqual(runner.read(self.args.out / 'plans/tierA_qwen3-32b_m80_auto.json')['server_defaults']['gpu_mem_gib'], 80)
        rows = runner.read(self.args.out / 'reports/summary.json')['cells']
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]['measurement_valid'])
        self.assertIsNone(runner.memory_exclusion(plan, 140))

    def test_failed_group_does_not_hide_next_independent_group(self):
        self.fail_group = 'tierA_qwen3-8b-awq_full_auto'
        self.assertEqual(self.execute({'tierA_qwen3-8b-awq_full_auto': small_plan(), 'tierA_qwen3-8b-awq_full_fp8': small_plan()}), 1)
        status = runner.read(self.args.out / 'status.json')
        self.assertEqual(status['groups']['tierA_qwen3-8b-awq_full_auto']['state'], 'incomplete')
        self.assertEqual(status['groups']['tierA_qwen3-8b-awq_full_fp8']['state'], 'passed')
        report = runner.read(self.args.out / 'reports/summary.json')
        self.assertEqual(report['expected_cells'], 2)
        self.assertEqual(report['valid_cells'], 1)

    def test_cleanup_failure_stops_remaining_groups(self):
        self.unsafe_group = 'tierA_qwen3-8b-awq_full_auto'
        with self.assertRaisesRegex(RuntimeError, 'unsafe to continue'):
            self.execute({'tierA_qwen3-8b-awq_full_auto': small_plan(), 'tierA_qwen3-8b-awq_full_fp8': small_plan()})
        self.assertNotIn('tierA_qwen3-8b-awq_full_fp8', self.calls_per_group)
        self.assertEqual(runner.read(self.args.out / 'status.json')['state'], 'failed')

    def test_jit_retries_once_and_keeps_evidence(self):
        self.cold_group = 'tierA_qwen3-8b-awq_full_auto'
        self.assertEqual(self.execute({'tierA_qwen3-8b-awq_full_auto': small_plan()}), 0)
        self.assertEqual(self.calls_per_group['tierA_qwen3-8b-awq_full_auto'], 2)
        status = runner.read(self.args.out / 'status.json')
        self.assertEqual(status['groups']['tierA_qwen3-8b-awq_full_auto']['measured_attempts'], 2)
        self.assertEqual(len(list((self.args.out / 'attempts').glob('*/tierA_qwen3-8b-awq_full_auto_cold_evidence.json'))), 1)
        self.assertEqual(len(list((self.args.out / 'attempts').glob('*/tierA_qwen3-8b-awq_full_auto_cold_run_log.json'))), 1)
        commands = [c for c in self.commands if Path(c[1]).name == 'run_cells.py']
        self.assertNotIn('--resume', commands[0])
        self.assertIn('--resume', commands[-1])
        recorded = [c for c in status['commands'] if Path(c[1]).name == 'run_cells.py']
        self.assertNotIn('--resume', recorded[0])
        self.assertIn('--resume', recorded[-1])

    def test_prepare_has_no_gpu_calls_and_tampered_trace_blocks_resume(self):
        self.args.prepare_only = True
        plans = {'tierA_qwen3-8b-awq_full_auto': small_plan()}
        self.assertEqual(self.execute(plans), 0)
        self.assertTrue(all(Path(c[1]).name == 'workload.py' for c in self.commands))
        (self.args.out / 'traces/ic_main_n800/requests.jsonl').write_text('changed\n')
        self.commands.clear()
        self.args.prepare_only, self.args.resume = False, True
        with self.assertRaisesRegex(RuntimeError, 'Resume inputs changed'):
            self.execute(plans)
        self.assertEqual(self.commands, [])

    def test_missing_model_weight_stops_before_any_process(self):
        (self.models / 'Qwen--Qwen3-8B-AWQ/model.safetensors').unlink()
        with self.assertRaisesRegex(RuntimeError, 'weight shards'):
            self.execute({'tierA_qwen3-8b-awq_full_auto': small_plan()})
        self.assertEqual(self.commands, [])

    def test_pytorch_bin_checkpoint_is_supported(self):
        folder = self.models / 'Qwen--Qwen3-8B-AWQ'
        (folder / 'model.safetensors').rename(folder / 'pytorch_model.bin')
        identity = runner.input_identity({'tierA_qwen3-8b-awq_full_auto': small_plan()}, self.models, self.data)
        self.assertIn('pytorch_model.bin', identity['model_files']['Qwen/Qwen3-8B-AWQ']['shards'])

    def test_calibration_uses_disjoint_trace_and_real_summary_pipeline(self):
        plan = small_plan()
        plan.update(trace='traces/ic_calib_n2400', duration_s=60, min_requests=30,
                    servers=[dict(name='ar', method='ar', rates=[1])])
        name = 'calib_qwen3-8b-awq'
        self.assertEqual(self.execute({name: plan}), 0)
        trace = next(c for c in self.commands if Path(c[1]).name == 'workload.py')
        self.assertEqual(trace[trace.index('--n') + 1], '2400')
        self.assertEqual(trace[trace.index('--part') + 1], 'calib')
        calibration = runner.read(self.args.out / 'runs' / name / 'calibration.json')
        self.assertAlmostEqual(calibration['slos']['primary'][0], .1)
        self.assertAlmostEqual(calibration['slos']['primary'][1], .015)
        report = runner.read(self.args.out / 'reports/summary.json')
        self.assertEqual(report['valid_cells'], 1)
        self.assertEqual(report['cells'][0]['kind'], 'rate')
        self.assertGreater(report['cells'][0]['goodput_rps'], 0)
        self.assertIsNone(report['cells'][0]['tokens_per_s_vs_ar'])

    def test_partial_resume_repeats_warmup_and_keeps_raw_directory(self):
        folder = self.root / 'run'
        cell = folder / 'ar_full/conc1'
        cell.mkdir(parents=True)
        (cell / 'requests.jsonl').write_text('keep this')
        entries = [dict(name='ar_full_warmup', healthy=True, cleanup_ok=True, cells=[]),
                   dict(name='ar_full', healthy=True, cleanup_ok=True, cells=[])]
        runner.save(folder / 'run_log.json', entries)
        runner.prepare_resume(folder, small_plan(), self.root / 'archive.json')
        self.assertEqual(runner.read(folder / 'run_log.json'), [])
        self.assertEqual(runner.read(self.root / 'archive.json'), entries)
        self.assertEqual((cell / 'requests.jsonl').read_text(), 'keep this')

    def test_old_calibration_metrics_are_not_reused_after_failed_rerun(self):
        plan = small_plan()
        plan['servers'] = [dict(name='ar', method='ar', rates=[1])]
        folder = self.root / 'out/runs/calib_a'
        folder.mkdir(parents=True)
        runner.save(folder / 'run_log.json', [dict(name='ar', healthy=True, cleanup_ok=True,
                    cells=[dict(rate=1, returncode=0, validation={'ok': True, 'n': 10})])])
        runner.save(folder / 'calibration.json', {'cells': {'ar@1': {'primary': {'goodput_rps': 999}}}})
        rows = runner.summarize_cells(self.root / 'out', {'calib_a': plan}, {'calib_a': {'state': 'incomplete'}})
        self.assertTrue(rows[0]['transport_valid'])
        self.assertFalse(rows[0]['measurement_valid'])
        self.assertNotIn('goodput_rps', rows[0])


if __name__ == '__main__':
    unittest.main()
