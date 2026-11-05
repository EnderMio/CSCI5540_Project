"""Minimal stand-in for the vLLM OpenAI server, for testing client.py and metrics.py without a GPU.

Streams `tokens_per_step` tokens every `step_s` seconds with continuous usage stats, serves /v1/models and a
Prometheus-style /metrics with the counters metrics.py reads. With --draft-every N, only every N-th step proposes a
draft, so the acceptance counters cover fewer steps than the stream does and the two tau estimates diverge as they do
for n-gram and SuffixDecoding.

Usage: python tests/fake_server.py --port 8011 --step-s 0.02 --tokens-per-step 2 --max-tokens 40
"""
import argparse
import asyncio
import json

from aiohttp import web

STATE = dict(running=0, waiting=0, drafts=0, drafted=0, accepted=0, preempt=0)


async def models(request):
    return web.json_response(dict(object='list', data=[dict(id='fake-model', object='model')]))


async def metrics(request):
    s = STATE
    lines = [f'vllm:num_requests_running{{model_name="fake"}} {s["running"]}',
             f'vllm:num_requests_waiting{{model_name="fake"}} {s["waiting"]}',
             f'vllm:kv_cache_usage_perc{{model_name="fake"}} {min(1.0, 0.1 * s["running"])}',
             f'vllm:num_preemptions_total{{model_name="fake"}} {s["preempt"]}',
             f'vllm:spec_decode_num_drafts_total{{model_name="fake"}} {s["drafts"]}',
             f'vllm:spec_decode_num_draft_tokens_total{{model_name="fake"}} {s["drafted"]}',
             f'vllm:spec_decode_num_accepted_tokens_total{{model_name="fake"}} {s["accepted"]}']
    return web.Response(text='\n'.join(lines) + '\n')


async def chat(request):
    a = request.app['args']
    if a.failure == 'http':
        return web.json_response(dict(error='injected failure'), status=500)
    body = await request.json()
    n = min(body.get('max_tokens', a.max_tokens), a.max_tokens)
    resp = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
    await resp.prepare(request)
    STATE['running'] += 1
    sent = step = 0
    try:
        while sent < n:
            await asyncio.sleep(a.step_s)
            step += 1
            # with --draft-every N only every N-th step proposes a draft, as n-gram and SuffixDecoding do when their
            # lookup misses; a step without a draft commits one token and is counted in no /metrics draft counter
            drafting = step % a.draft_every == 0
            k = min(a.tokens_per_step if drafting else 1, n - sent)
            sent += k
            if drafting:
                STATE['drafts'] += 1
                STATE['drafted'] += a.tokens_per_step
                STATE['accepted'] += k - 1
            fin = 'length' if sent >= n and a.failure != 'unfinished' else None
            ev = dict(choices=[dict(index=0, delta=dict(content='' if a.failure == 'empty' else ' tok' * k), finish_reason=fin)],
                      usage=dict(prompt_tokens=10, completion_tokens=sent, total_tokens=10 + sent))
            await resp.write(f'data: {json.dumps(ev)}\n\n'.encode())
        await resp.write(b'data: [DONE]\n\n')
    finally:
        STATE['running'] -= 1
    return resp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8011)
    ap.add_argument('--step-s', type=float, default=0.02)
    ap.add_argument('--tokens-per-step', type=int, default=2)
    ap.add_argument('--draft-every', type=int, default=1, help='propose a draft only every N-th step (1 = every step)')
    ap.add_argument('--max-tokens', type=int, default=40)
    ap.add_argument('--failure', choices=['http', 'empty', 'unfinished'], default=None)
    a = ap.parse_args()
    app = web.Application()
    app['args'] = a
    app.add_routes([web.get('/v1/models', models), web.get('/metrics', metrics), web.post('/v1/chat/completions', chat)])
    web.run_app(app, host='127.0.0.1', port=a.port, print=None)


if __name__ == '__main__':
    main()
