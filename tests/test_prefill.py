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
