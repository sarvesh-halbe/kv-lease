"""A fake OpenAI-compatible chat server, for testing the replayer without a GPU.

It answers /v1/chat/completions with streamed filler tokens and sleeps to
imitate the time a real server would take:

    prefill time = prompt_tokens * prefill_ms_per_token   (reading the prompt)
    decode time  = output_tokens * decode_ms_per_token    (writing the answer)

and it runs at most --max-concurrent requests at once, so extra requests wait
in a queue the way they would on a busy GPU.

This is a *test double*, not a model of vLLM. It has no KV cache, no
batching speed-ups and no eviction, and its numbers mean nothing about real
performance. Its only job is to let us check that the replayer sends the right
requests, measures time correctly and survives concurrency.

Usage:
    python -m kvlease.bench.fake_server --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

from aiohttp import web


def _count_tokens(messages: list[dict]) -> int:
    # Rough word count, matching how the replayer builds filler text.
    return sum(len(str(m.get("content", "")).split()) for m in messages)


def make_app(prefill_ms_per_token: float, decode_ms_per_token: float, max_concurrent: int,
             seen: list[dict] | None = None) -> web.Application:
    """seen, if given, collects every chat request body (for tests)."""
    slots = asyncio.Semaphore(max_concurrent)
    stats = {"requests": 0, "max_waiting": 0, "waiting": 0}

    async def models(_req: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": "fake-model", "object": "model"}]})

    async def chat(req: web.Request) -> web.StreamResponse:
        body = await req.json()
        if seen is not None:
            seen.append(body)
        prompt_tokens = _count_tokens(body.get("messages", []))
        out_tokens = int(body.get("max_tokens") or 16)
        stats["requests"] += 1
        stats["waiting"] += 1
        stats["max_waiting"] = max(stats["max_waiting"], stats["waiting"])

        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        async with slots:  # queueing happens here
            stats["waiting"] -= 1
            await asyncio.sleep(prompt_tokens * prefill_ms_per_token / 1000)
            created = int(time.time())
            for i in range(out_tokens):
                await asyncio.sleep(decode_ms_per_token / 1000)
                chunk = {
                    "id": "fake", "object": "chat.completion.chunk", "created": created,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "delta": {"content": f" tok{i}"}, "finish_reason": None}],
                }
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": out_tokens,
                 "total_tokens": prompt_tokens + out_tokens}
        final = {"id": "fake", "object": "chat.completion.chunk", "choices": [], "usage": usage}
        await resp.write(f"data: {json.dumps(final)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def get_stats(_req: web.Request) -> web.Response:
        return web.json_response(stats)

    app = web.Application()
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_get("/stats", get_stats)
    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--prefill-ms-per-token", type=float, default=0.05)
    p.add_argument("--decode-ms-per-token", type=float, default=10.0)
    p.add_argument("--max-concurrent", type=int, default=4)
    a = p.parse_args()
    web.run_app(make_app(a.prefill_ms_per_token, a.decode_ms_per_token, a.max_concurrent), port=a.port)


if __name__ == "__main__":
    main()
