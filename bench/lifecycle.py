"""Process-group cleanup and single-GPU guards shared by benchmark runners (POSIX)."""
import contextlib
import fcntl
import hashlib
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path


def group_alive(pgid):
    # Ignore zombies: they hold no GPU resources and cannot respond to signals.
    if Path('/proc/self/stat').exists():
        for path in Path('/proc').glob('[0-9]*/stat'):
            try:
                fields = path.read_text().rsplit(')', 1)[1].split()
                if int(fields[2]) == pgid and fields[0] != 'Z':
                    return True
            except (OSError, ValueError, IndexError):
                continue
        return False
    r = subprocess.run(['ps', '-axo', 'pgid=,stat='], capture_output=True, text=True, check=True)
    return any(int(parts[0]) == pgid and not parts[1].startswith('Z')
               for line in r.stdout.splitlines() if len(parts := line.split()) >= 2)


def stop_group(proc, timeout=20):
    """Clean descendants even when the session leader has already exited."""
    stop_process_group(proc.pid, timeout, proc)
    return proc.returncode


def stop_process_group(pgid, timeout=20, proc=None):
    if pgid == os.getpgrp():
        raise RuntimeError('refusing to signal the benchmark runner process group')
    # Repeated Ctrl-C / SIGTERM must not interrupt cleanup halfway through.
    with ignore_shutdown_signals():
        try:
            os.killpg(pgid, signal.SIGINT)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc is not None:
                proc.poll()  # reap the leader, but keep checking its descendants
            if not group_alive(pgid):
                break
            time.sleep(0.1)
        if group_alive(pgid):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if proc is not None:
            proc.wait(timeout=10)
        deadline = time.monotonic() + 10
        while group_alive(pgid) and time.monotonic() < deadline:
            time.sleep(0.1)
        if group_alive(pgid):
            raise RuntimeError(f'process group {pgid} survived cleanup; refusing to start another server')


@contextlib.contextmanager
def ignore_shutdown_signals():
    old = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)


@contextlib.contextmanager
def shutdown_signals():
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    old = {s: signal.signal(s, interrupted) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)


def run_client(cmd, heartbeat=None, interval=20):
    """A client is also cleaned when its runner is interrupted. `heartbeat`, if given, is called every `interval`
    seconds while the client runs (retrying communicate() after a timeout loses no output)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    try:
        while True:
            try:
                stdout, stderr = proc.communicate(timeout=interval if heartbeat and interval > 0 else None)
                break
            except subprocess.TimeoutExpired:
                heartbeat()
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
    finally:
        stop_group(proc)


def run_foreground(cmd, cwd=None, log_path=None):
    """Forward interruption to a nested runner and allow its own cleanup to finish."""
    with contextlib.ExitStack() as stack:
        log = stack.enter_context(Path(log_path).open('a')) if log_path else None
        proc = subprocess.Popen(cmd, cwd=cwd, start_new_session=True, text=True,
                                stdout=subprocess.PIPE if log else None,
                                stderr=subprocess.STDOUT if log else None)
        try:
            if log:
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
            return proc.wait()
        finally:
            stop_group(proc, timeout=90)
            if proc.stdout:
                proc.stdout.close()


def gpu_query(field):
    dev = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    r = subprocess.run(['nvidia-smi', '-i', dev, f'--query-gpu={field}', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True, timeout=15, check=True)
    return r.stdout.strip()


def gpu_memory_used():
    return [int(gpu_query('memory.used'))]


def wait_gpu_idle(max_mib, timeout=60, progress=None):
    deadline = time.monotonic() + timeout
    while True:
        used = gpu_memory_used()
        if used[0] <= max_mib:
            return used
        if time.monotonic() >= deadline:
            raise RuntimeError(f'GPU still uses {used[0]} MiB (limit {max_mib} MiB). '
                               'Inspect nvidia-smi and ps for leftover EngineCore processes; no processes were killed by name.')
        if progress:
            progress(f'waiting for GPU memory release: {used[0]} MiB, limit {max_mib} MiB')
        time.sleep(min(2, max(0, deadline - time.monotonic())))


@contextlib.contextmanager
def file_lock(path):
    with path.open('a+') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'another benchmark holds lock {path}') from None
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


@contextlib.contextmanager
def gpu_lock():
    """Prevent concurrent runners for the same user and physical GPU, even across repositories."""
    key = hashlib.sha256(gpu_query('uuid').encode()).hexdigest()[:20]
    path = Path(tempfile.gettempdir()) / f'csci5540-gpu-{os.getuid()}-{key}.lock'
    with file_lock(path):
        yield
