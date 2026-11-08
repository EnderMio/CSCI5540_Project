"""Open-loop replay of a request trace against a vLLM OpenAI-compatible server, with a /metrics scraper.

Each request is sent at its scheduled time t_unit / rate regardless of earlier completions, so server-side queueing
is part of the measurement. Streaming chunks are timestamped; with continuous usage stats every chunk carries the
cumulative completion-token count, so tokens committed per engine step are observable for SD methods.

Usage:
  python bench/client.py --trace traces/ic_main_n800 --rate 2.0 --url http://127.0.0.1:8000 \
      --max-tokens 512 --out runs/<cell>
"""
import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import aiohttp

METRIC_RE = re.compile(r'^(vllm:[a-zA-Z0-9_]+)(\{[^}]*\})? ([0-9.eE+-]+|NaN)$')


async def one_request(session, a, r, t0, served):
    sched = r['t_unit'] / a.rate
    await asyncio.sleep(max(0.0, t0 + sched - time.monotonic()))
    rec = dict(id=r['id'], stratum=r['stratum'], input_tokens=r['input_tokens'], scheduled=sched,
               sent=time.monotonic() - t0, chunks=[], text='', finish_reason=None, error=None)
    body = dict(model=served, messages=r['messages'], max_tokens=a.max_tokens, temperature=a.temperature,
                stream=True, stream_options=dict(include_usage=True, continuous_usage_stats=True),
                chat_template_kwargs=dict(enable_thinking=False))
    if getattr(a, 'top_p', None) is not None:
        body['top_p'] = a.top_p
    if getattr(a, 'top_k', None) is not None:
        body['top_k'] = a.top_k
    if a.seed is not None:  # a per-request seed makes vLLM fall back from FlashInfer to the PyTorch sampler
        body['seed'] = a.seed
    try:
        async with session.post(f'{a.url}/v1/chat/completions', json=body) as resp:
            if resp.status != 200:
                rec['error'] = f'http {resp.status}: {(await resp.text())[:500]}'
            else:
                async for raw in resp.content:
                    line = raw.decode().strip()
                    if not line.startswith('data: ') or line == 'data: [DONE]':
                        continue
                    ev = json.loads(line[6:])
                    now = time.monotonic() - t0
                    usage = ev.get('usage') or {}
                    piece = ''
                    for ch in ev.get('choices') or []:
                        piece += (ch.get('delta') or {}).get('content') or ''
                        rec['finish_reason'] = ch.get('finish_reason') or rec['finish_reason']
                    if usage:
                        rec['prompt_tokens'] = usage.get('prompt_tokens')
                        rec['completion_tokens'] = usage.get('completion_tokens')
                    if piece or usage.get('completion_tokens'):
                        rec['chunks'].append((round(now, 6), usage.get('completion_tokens'), len(piece)))
                    rec['text'] += piece
    except Exception as exc:  # timeouts and disconnects are outcomes, not crashes
        rec['error'] = repr(exc)[:500]
    rec['finished'] = time.monotonic() - t0
    return rec


async def scrape(session, a, t0, stop, path):
    with open(path, 'w') as f:
        while not stop.is_set():
            try:
                async with session.get(f'{a.url}/metrics') as resp:
                    txt = await resp.text()
                vals = {}
                for line in txt.splitlines():
                    m = METRIC_RE.match(line)
                    if m and not m.group(1).endswith(('_bucket', '_created')):
                        vals[m.group(1) + (m.group(2) or '')] = float(m.group(3))
                f.write(json.dumps(dict(t=round(time.monotonic() - t0, 4), m=vals)) + '\n')
            except Exception as exc:
                f.write(json.dumps(dict(t=round(time.monotonic() - t0, 4), error=repr(exc)[:200])) + '\n')
            try:
                await asyncio.wait_for(stop.wait(), timeout=a.scrape_interval)
            except asyncio.TimeoutError:
                pass


async def main_async(a):
    with open(Path(a.trace) / 'requests.jsonl') as f:
        reqs = [json.loads(l) for l in f]
    if a.limit:
        reqs = reqs[:a.limit]
    if not reqs:
        raise ValueError('trace contains no requests')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    timeout = aiohttp.ClientTimeout(total=a.request_timeout)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        async with session.get(f'{a.url}/v1/models') as resp:
            served = (await resp.json())['data'][0]['id']
        stop = asyncio.Event()
        t0 = time.monotonic()
        wall0 = time.time()
        scraper = asyncio.create_task(scrape(session, a, t0, stop, out / 'metrics.jsonl'))
        recs = await asyncio.gather(*(one_request(session, a, r, t0, served) for r in reqs))
        stop.set()
        await scraper
    with open(out / 'requests.jsonl', 'w') as f:
        for rec in recs:
            f.write(json.dumps(rec) + '\n')
    (out / 'client.json').write_text(json.dumps(dict(vars(a), served_model=served, wall_start=wall0,
                                                     n_requests=len(reqs)), indent=1))
    n_err = sum(1 for r in recs if r['error'])
    invalid = sum(1 for r in recs if r['error'] or not r['text'].strip()
                  or r['finish_reason'] not in ('stop', 'length'))
    print(json.dumps(dict(n=len(recs), errors=n_err, invalid=invalid, last_finish=max(r['finished'] for r in recs))))
    return 1 if invalid else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', required=True)
    ap.add_argument('--rate', type=float, required=True, help='requests per second')
    ap.add_argument('--url', default='http://127.0.0.1:8000')
    ap.add_argument('--max-tokens', type=int, default=512)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=None)
    ap.add_argument('--top-k', type=int, default=None)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--limit', type=int, default=0, help='use only the first N requests')
    ap.add_argument('--request-timeout', type=float, default=900.0)
    ap.add_argument('--scrape-interval', type=float, default=0.5)
    ap.add_argument('--out', required=True)
    raise SystemExit(asyncio.run(main_async(ap.parse_args())))


if __name__ == '__main__':
    main()
