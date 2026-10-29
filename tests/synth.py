"""Builders for synthetic run directories, so the summarizers can be tested without a server or a GPU.

Importing this module also puts bench/ on sys.path: the bench scripts import each other by plain module name
(microbench imports client and metrics), so they are only importable with that directory on the path.
"""
import json
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / 'bench'
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))


def free_port():
    """A port free at this moment; the fake server binds it right after."""
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def request_record(i, scheduled, chunks, finish_reason='stop', error=None, completion_tokens=None, sent=None,
                   finished=None, text='out', stratum=0, input_tokens=10):
    """One line of a client.py requests.jsonl. chunks are (t, cumulative completion tokens, characters)."""
    return dict(id=i, stratum=stratum, input_tokens=input_tokens, scheduled=scheduled,
                sent=scheduled if sent is None else sent, chunks=[list(c) for c in chunks], text=text,
                finish_reason=finish_reason, error=error,
                completion_tokens=completion_tokens if completion_tokens is not None else (chunks[-1][1] if chunks else 0),
                finished=finished if finished is not None else (chunks[-1][0] if chunks else scheduled))


def steady_chunks(n_chunks, tokens_per_chunk, dt):
    """Chunks at dt, 2*dt, ... each committing tokens_per_chunk tokens, as a steady decode would stream them."""
    return [(round((i + 1) * dt, 6), (i + 1) * tokens_per_chunk, 4 * tokens_per_chunk) for i in range(n_chunks)]


def metrics_samples(times, running=2.0, kv=0.5, waiting=0.0, counters=None):
    """/metrics samples at `times`. `counters` maps a metric name to its total increase over the whole span; the
    samples start from a non-zero base, so a summarizer that reads absolute values instead of deltas fails."""
    counters = counters or {}
    rows, n = [], max(len(times) - 1, 1)
    for i, t in enumerate(times):
        m = {'vllm:num_requests_running{model_name="t"}': running,
             'vllm:kv_cache_usage_perc{model_name="t"}': kv,
             'vllm:num_requests_waiting{model_name="t"}': waiting}
        for name, total in counters.items():
            m[f'{name}{{model_name="t"}}'] = 1000.0 + total * i / n
        rows.append((t, m))
    return rows


def write_cell(cdir, records, samples=()):
    """Write one cell directory the way client.py and microbench.py do."""
    cdir = Path(cdir)
    cdir.mkdir(parents=True, exist_ok=True)
    with open(cdir / 'requests.jsonl', 'w') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')
    if samples:
        with open(cdir / 'metrics.jsonl', 'w') as f:
            for t, m in samples:
                f.write(json.dumps(dict(t=round(t, 4), m=m)) + '\n')
    return cdir


def write_summary(cdir, tokens_per_s, step_ms, tau_obs=1.0, sd_mean_accept_len=None, running_mean=4.0,
                  kv_usage_max=0.4, preemptions=0, **extra):
    """A microbench summary.json, for the tools that read summaries rather than raw cells."""
    cdir = Path(cdir)
    cdir.mkdir(parents=True, exist_ok=True)
    s = dict(tokens_per_s=tokens_per_s, step_ms=step_ms, tau_obs=tau_obs,
             sd_mean_accept_len=tau_obs if sd_mean_accept_len is None else sd_mean_accept_len,
             running_mean=running_mean, kv_usage_max=kv_usage_max, preemptions=preemptions, **extra)
    (cdir / 'summary.json').write_text(json.dumps(s, indent=1))
    return s
