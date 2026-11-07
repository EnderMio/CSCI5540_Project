"""Regression tests for the interrupted H200 smoke; no GPU or vLLM required."""
import argparse
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import synth
import lifecycle
import run_cells
import server


class ProcessCleanup(unittest.TestCase):
    def test_sigterm_to_outer_runner_cleans_nested_server_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            ready = Path(tmp) / 'server_pid'
            inner = Path(tmp) / 'inner.py'
            outer = Path(tmp) / 'outer.py'
            bench = str(synth.ROOT / 'bench')
            inner.write_text(f'''import sys,subprocess,time,pathlib
sys.path.insert(0,{bench!r})
import lifecycle
with lifecycle.shutdown_signals():
    proc = subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True)
    try:
        ready_path = pathlib.Path({str(ready)!r})
        ready_tmp = ready_path.with_suffix('.tmp')
        ready_tmp.write_text(str(proc.pid))
        ready_tmp.replace(ready_path)
        time.sleep(60)
    finally:
        lifecycle.stop_group(proc)
''')
            outer.write_text(f'''import sys
sys.path.insert(0,{bench!r})
import lifecycle
with lifecycle.shutdown_signals():
    lifecycle.run_foreground([sys.executable,{str(inner)!r}],log_path={str(Path(tmp) / 'run.log')!r})
''')
            proc = subprocess.Popen([sys.executable, str(outer)], start_new_session=True,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            child_pid = None
            try:
                deadline = time.monotonic() + 5
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(ready.exists())
                child_pid = int(ready.read_text())
                proc.terminate()
                self.assertEqual(proc.wait(10), 143)
                self.assertFalse(lifecycle.group_alive(child_pid))
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(5)
                if child_pid:
                    try:
                        os.killpg(child_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_exited_leader_does_not_hide_a_live_child_which_ignores_sigint(self):
        with tempfile.TemporaryDirectory() as tmp:
            ready = Path(tmp) / 'ready'
            child = ('import signal,time,pathlib,os; signal.signal(signal.SIGINT,signal.SIG_IGN); '
                     f'pathlib.Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(60)')
            leader = subprocess.Popen([sys.executable, '-c',
                                       f'import subprocess,sys; subprocess.Popen([sys.executable,"-c",{child!r}])'],
                                      start_new_session=True)
            try:
                deadline = time.monotonic() + 5
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(ready.exists())
                leader.wait(5)
                self.assertTrue(lifecycle.group_alive(leader.pid))
                server.stop(leader, timeout=0.1)
                self.assertFalse(lifecycle.group_alive(leader.pid))
            finally:
                try:
                    os.killpg(leader.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                leader.wait(5)

    def test_interrupt_during_startup_cleans_the_spawned_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = [sys.executable, '-c', 'import time; time.sleep(60)']
            with patch.object(server, 'build_args', return_value=(args, None)), \
                 patch.object(server, 'wait_for_server', side_effect=KeyboardInterrupt), \
                 patch.object(server, 'stop', wraps=server.stop) as stop:
                with self.assertRaises(KeyboardInterrupt):
                    server.launch(tmp, port=0)
                proc = stop.call_args[0][0]
                self.assertIsNotNone(proc.poll())
                self.assertFalse(lifecycle.group_alive(proc.pid))

    def test_occupied_port_is_rejected_before_launch(self):
        import socket
        with socket.socket() as sock, tempfile.TemporaryDirectory() as tmp:
            sock.bind(('127.0.0.1', 0))
            sock.listen()
            with patch.object(server, 'build_args', return_value=([], None)), patch.object(server.subprocess, 'Popen') as popen:
                with self.assertRaises(OSError):
                    server.launch(tmp, port=sock.getsockname()[1])
                popen.assert_not_called()


class RunnerRegression(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.plan = dict(trace=str(self.root / 'trace'), limit=1,
                         servers=[dict(name='ar', method='ar', rates=[2]), dict(name='sd', method='ngram_gpu', rates=[2])])
        (self.root / 'trace').mkdir()
        (self.root / 'trace/requests.jsonl').write_text('{"id":0}\n')
        self.path = self.root / 'plan.json'
        self.path.write_text(json.dumps(self.plan))
        self.args = argparse.Namespace(plan=str(self.path), models='/models', out=str(self.root / 'out'),
                                       port=8000, deadline=0, strict=True, fail_fast=False, resume=False,
                                       max_idle_mib=1024, release_timeout=0)
        for name, value in [('gpu_lock', contextlib.nullcontext), ('gpu_memory_used', lambda: [0]),
                            ('wait_gpu_idle', lambda *a, **k: [0])]:
            patcher = patch.object(lifecycle, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.info = dict(healthy=True, capacity={}, startup_s=1, failure=None)

    def invoke(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            run_cells.run_plan(self.args)

    def test_a_zero_exit_client_with_failed_requests_does_not_pass(self):
        def client(cmd, **kw):
            out = Path(cmd[cmd.index('--out') + 1])
            out.mkdir(parents=True)
            (out / 'requests.jsonl').write_text(json.dumps(dict(error='HTTP 500', text='', finish_reason=None)) + '\n')
            return subprocess.CompletedProcess(cmd, 0, '', '')
        with patch.object(server, 'launch', return_value=(Mock(), self.info)), patch.object(server, 'stop', return_value=0), \
             patch.object(lifecycle, 'run_client', side_effect=client):
            with self.assertRaises(SystemExit):
                self.invoke()
        s = json.loads((self.root / 'out/summary.json').read_text())
        self.assertFalse(s['complete'])
        self.assertEqual(s['failed_cells'], ['ar', 'sd'])

    def test_a_cell_exception_still_stops_server_and_aborts_later_servers(self):
        with patch.object(server, 'launch', return_value=(Mock(), self.info)) as launch, \
             patch.object(server, 'stop', return_value=0) as stop, \
             patch.object(lifecycle, 'run_client', side_effect=RuntimeError('client broke')):
            with self.assertRaises(SystemExit):
                self.invoke()
            self.assertEqual(launch.call_count, 1)
            stop.assert_called_once()
        log = json.loads((self.root / 'out/run_log.json').read_text())
        self.assertTrue(log[0]['cleanup_ok'])
        self.assertEqual(log[1]['skipped'], 'runner_error')

    def test_failed_memory_release_stops_next_server(self):
        info = dict(self.info, healthy=False, failure=dict(kind='kv_budget_exhausted', detail='no cache'))
        with patch.object(server, 'launch', return_value=(Mock(), info)) as launch, \
             patch.object(server, 'stop', return_value=0), \
             patch.object(lifecycle, 'wait_gpu_idle', side_effect=[[0], RuntimeError('still busy')]):
            with self.assertRaises(SystemExit):
                self.invoke()
            self.assertEqual(launch.call_count, 1)
        self.assertEqual(json.loads((self.root / 'out/summary.json').read_text())['blocked'], 'cleanup_failed')

    def test_legacy_success_is_not_resumed_without_validated_outputs_and_fingerprint(self):
        out = self.root / 'out'
        out.mkdir()
        (out / 'run_log.json').write_text(json.dumps([dict(name='ar', healthy=True, cells=[dict(returncode=0)])]))
        self.args.resume = True
        self.args.deadline = 1
        with self.assertRaises(SystemExit):
            self.invoke()
        self.assertEqual(json.loads((out / 'summary.json').read_text())['resumed'], 0)

    def test_changed_plan_is_not_resumed(self):
        out = self.root / 'out'
        out.mkdir()
        old = dict(self.plan, max_tokens=123)
        (out / 'run_log.json').write_text(json.dumps([dict(name='ar', healthy=True, cleanup_ok=True, cells=[],
             fingerprint=run_cells.fingerprint(old, old['servers'][0], '/models'))]))
        self.args.resume = True
        self.args.deadline = 1
        with self.assertRaises(SystemExit):
            self.invoke()
        self.assertEqual(json.loads((out / 'summary.json').read_text())['resumed'], 0)

    def test_request_validation_rejects_short_or_empty_or_unfinished_outputs(self):
        for row in [dict(error=None, text='', finish_reason='stop'),
                    dict(error=None, text='partial', finish_reason=None)]:
            (self.root / 'requests.jsonl').write_text(json.dumps(row) + '\n')
            self.assertFalse(run_cells.validate_requests(self.root, 1)['ok'])
        (self.root / 'requests.jsonl').write_text(json.dumps(dict(error=None, text='ok', finish_reason='stop')) + '\n')
        self.assertFalse(run_cells.validate_requests(self.root, 2)['ok'])


if __name__ == '__main__':
    unittest.main()
