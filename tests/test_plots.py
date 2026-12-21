"""Sweep plots: runs grouped by config and agent count, mean and min-max per point."""

import json

import pytest

from kvlease.bench.plots import _spread_labels, load, plot, series


def write_run(path, name, agents, hit, waiting, span, total=None, offload=None):
    rows = [{"job_id": "j0", "turn": 0, "num_turns": 1, "ready_s": 0.0, "first_token_s": 0.1,
             "done_s": span, "prompt_tokens": 10, "completion_tokens": 1, "cached_tokens": 0,
             "requested_output_tokens": 1, "tool_seconds": 0.0, "error": None, "agent": 0}]
    server = {"record": "server_metrics", "delta": {"prefix_cache_queries": 100.0},
              "prefix_cache_hit_rate": hit, **({} if total is None else {"total_hit_rate": total}),
              "during": {"requests_waiting": {"peak": 3, "mean": waiting}, "kv_cache_usage": None}}
    run = {"record": "run", "name": name, "arrival": {"mode": "closed_loop", "agents": agents},
           "seed": 1, "server": {} if offload is None else {"kv_offloading_size": offload}, "kv_cache": {"kv_blocks": 1024}}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows + [server, run]))
    return str(path)


def test_groups_by_config_and_agents(tmp_path):
    files = [write_run(tmp_path / "s8a.jsonl", "stock", 8, 0.5, 1.0, 2.0),
             write_run(tmp_path / "s8b.jsonl", "stock", 8, 0.7, 3.0, 4.0),
             write_run(tmp_path / "s4.jsonl", "stock", 4, 0.8, 0.0, 1.0),
             write_run(tmp_path / "p8.jsonl", "pin", 8, 0.6, 2.0, 2.0)]
    data = load(files, {"stock": "Stock"})
    assert list(data) == ["Stock", "pin"]  # command-line order
    hit = series(data, "hit-rate")
    assert hit["Stock"] == [(4, 80.0, 80.0, 80.0), (8, pytest.approx(60.0), 50.0, 70.0)]
    assert series(data, "waiting-mean")["pin"] == [(8, 2.0, 2.0, 2.0)]
    assert [round(x[1], 3) for x in series(data, "throughput")["Stock"]] == [1.0, 0.375]


def test_end_labels_keep_order_and_gap():
    ys = _spread_labels([5.0, 5.1, 9.0, 5.05], 1.0)
    order = sorted(range(4), key=lambda i: [5.0, 5.1, 9.0, 5.05][i])
    placed = [ys[i] for i in order]
    assert all(b - a >= 1.0 - 1e-9 for a, b in zip(placed, placed[1:]))


def test_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    data = load([write_run(tmp_path / "a.jsonl", "stock", 4, 0.5, 1.0, 2.0),
                 write_run(tmp_path / "b.jsonl", "stock", 8, 0.4, 2.0, 2.0)])
    out = tmp_path / "x-throughput.png"
    plot(data, "throughput", out, "t")
    assert out.read_bytes()[:4] == b"\x89PNG"


def test_offload_runs_plot_gpu_plus_cpu_hits(tmp_path):
    files = [write_run(tmp_path / "s.jsonl", "stock", 12, 0.08, 2.0, 2.0),
             write_run(tmp_path / "o.jsonl", "offload", 12, 0.05, 2.0, 2.0, total=0.6, offload=20)]
    hit = series(load(files), "hit-rate")
    assert hit["stock"] == [(12, 8.0, 8.0, 8.0)]
    assert hit["offload"] == [(12, 60.0, 60.0, 60.0)]  # total_hit_rate, not the GPU-only 5%


def test_offload_line_is_labelled(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import matplotlib.axes
    labels = []
    orig = matplotlib.axes.Axes.plot
    def spy(self, *a, **k):
        if "label" in k:
            labels.append(k["label"])
        return orig(self, *a, **k)
    monkeypatch.setattr(matplotlib.axes.Axes, "plot", spy)
    data = load([write_run(tmp_path / "s.jsonl", "stock", 12, 0.08, 2.0, 2.0),
                 write_run(tmp_path / "o.jsonl", "offload", 12, 0.05, 2.0, 2.0, total=0.6, offload=20)])
    plot(data, "hit-rate", tmp_path / "h.png", "t")
    assert labels == ["stock", "offload (GPU + CPU)"]
    labels.clear()
    plot(data, "throughput", tmp_path / "t.png", "t")
    assert labels == ["stock", "offload"]
