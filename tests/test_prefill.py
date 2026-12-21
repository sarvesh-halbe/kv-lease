"""Prefill tokens computed: prompt tokens minus cached tokens, over turns that report both."""

from kvlease.bench.metrics import prefill_tokens


def test_computed_is_prompt_minus_cached():
    rows = [{"prompt_tokens": 1000, "cached_tokens": 0},
            {"prompt_tokens": 1500, "cached_tokens": 992},
            {"prompt_tokens": 800, "cached_tokens": None},   # failed turn: skipped
            {"prompt_tokens": None, "cached_tokens": None}]
    assert prefill_tokens(rows) == {"prompt": 2500, "cached": 992, "computed": 1508}


def test_none_without_usage():
    assert prefill_tokens([{"prompt_tokens": None, "cached_tokens": None}]) is None


def test_summary_has_longest_ttft(tmp_path):
    import json
    from kvlease.bench.metrics import summarize
    rows = [{"job_id": "a", "turn": k, "num_turns": 2, "ready_s": float(k), "first_token_s": k + w,
             "done_s": k + w + 0.1, "prompt_tokens": 10, "completion_tokens": 1, "cached_tokens": 0,
             "requested_output_tokens": 1, "tool_seconds": 0.0, "error": None, "agent": 0}
            for k, w in ((0, 0.2), (1, 1.5))]
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert summarize(p)["ttft_s"]["max"] == 1.5
