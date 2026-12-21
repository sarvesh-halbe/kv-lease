"""Plot a sweep against agent count: throughput, hit rate and waiting mean vs A.

One line per server config (the run record's "name"), at the mean over that
config's runs at each A, with a thin min–max bar when there are repeats. Each
metric is saved as its own PNG: <prefix>-throughput.png, <prefix>-hit-rate.png,
<prefix>-waiting-mean.png.

Usage (repo root; needs the plots extra: pip install -e .[plots]):
    python -m kvlease.bench.plots --out docs/runs/ttl-sweep-2 \\
        --label llama8b-awq-1024=Stock --label llama8b-awq-1024-ttl1=T=1 \\
        results/llama8b-1024-agents-*.jsonl results/ttl1-a*-r*.jsonl

Configs are drawn in the order their first file appears on the command line.
Hit rate is the server's per-run prefix-cache hit rate (from /metrics), and
waiting mean is the mean of the ~1 s samples of vllm:num_requests_waiting.
For a config run with CPU offloading (kv_offloading_size), hit rate is
total_hit_rate instead, GPU + CPU hits, and its line is labelled "(GPU + CPU)":
the GPU-only rate can fall when offloading is on.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from collections import defaultdict
from pathlib import Path

from kvlease.bench.metrics import summarize

def offloaded(s: dict) -> bool:
    """Whether a run summary's server kept a CPU copy of the KV cache."""
    return bool((s.get("run") or {}).get("kv_offloading_size"))


def hit_rate(s: dict) -> float:
    srv = s["server"]
    return 100 * (srv["total_hit_rate"] if offloaded(s) else srv["prefix_cache_hit_rate"])


METRICS = {
    "throughput": ("Throughput (jobs/s)", lambda s: s["throughput_jobs_per_s"]),
    "hit-rate": ("Prefix-cache hit rate (%)", hit_rate),
    "waiting-mean": ("Waiting requests, mean",
                     lambda s: s["server"]["during"]["requests_waiting"]["mean"]),
}

# Categorical slots in fixed order (validated: CVD-separated adjacent pairs).
# Slots 2-5 sit under 3:1 contrast on white, so every line also gets its own
# marker shape and a direct label at its end.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#bdbdbd"


def run_record(path: str | Path) -> dict:
    for line in reversed(Path(path).read_text().splitlines()):
        r = json.loads(line)
        if r.get("record") == "run":
            return r
    raise ValueError(f"{path}: no run record")


def load(paths: list[str], labels: dict[str, str] | None = None) -> dict[str, dict[int, list[dict]]]:
    """{config label: {agents: [summary per run]}}, configs in first-seen order."""
    labels = labels or {}
    out: dict[str, dict[int, list[dict]]] = {}
    for p in paths:
        run = run_record(p)
        agents = (run.get("arrival") or {}).get("agents")
        if agents is None:
            raise ValueError(f"{p}: not a closed-loop --agents run")
        name = labels.get(run["name"], run["name"])
        out.setdefault(name, defaultdict(list))[agents].append(summarize(p))
    return out


def series(data: dict[str, dict[int, list[dict]]], metric: str) -> dict[str, list[tuple[int, float, float, float]]]:
    """{config: [(A, mean, min, max)]} for one metric, sorted by A."""
    get = METRICS[metric][1]
    out = {}
    for name, by_a in data.items():
        pts = []
        for a in sorted(by_a):
            xs = [get(s) for s in by_a[a]]
            pts.append((a, sum(xs) / len(xs), min(xs), max(xs)))
        out[name] = pts
    return out


def _spread_labels(ys: list[float], min_gap: float) -> list[float]:
    """Push end labels apart so they are at least min_gap apart, keeping order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = [ys[i] for i in order]
    for k in range(1, len(placed)):
        placed[k] = max(placed[k], placed[k - 1] + min_gap)
    shift = max(0.0, (placed[-1] - max(ys))) / 2 if placed else 0.0  # recentre the stack
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = placed[k] - shift
    return out


def _legend_cols(names: list[str], width: int = 100) -> int:
    """Most columns (up to 5) whose labels fit in about `width` characters, split the way matplotlib does."""
    for ncol in range(min(len(names), 5), 1, -1):
        rows, extra = divmod(len(names), ncol)
        sizes = [rows + (i < extra) for i in range(ncol)]
        starts = [sum(sizes[:i]) for i in range(ncol)]
        cols = [names[s:s + n] for s, n in zip(starts, sizes)]
        if sum(max(map(len, c)) + 6 for c in cols) <= width:
            return ncol
    return 1


def plot(data: dict[str, dict[int, list[dict]]], metric: str, path: str | Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(data) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} configs per plot")
    ylabel = METRICS[metric][0]
    pts = series(data, metric)
    if metric == "hit-rate":  # offload configs plot GPU + CPU hits; say so on their lines
        cpu = {n for n, by_a in data.items() if any(offloaded(s) for runs in by_a.values() for s in runs)}
        pts = {(f"{n} (GPU + CPU)" if n in cpu else n): p for n, p in pts.items()}
        if cpu:
            ylabel = "Prefix-cache hit rate (%), GPU + CPU where offloaded"
    all_a = sorted({a for p in pts.values() for a, *_ in p})

    plt.rcParams.update({"font.size": 10, "font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
    ends = []
    for i, (name, p) in enumerate(pts.items()):
        color = SERIES[i]
        a = [x[0] for x in p]
        mean = [x[1] for x in p]
        ax.vlines(a, [x[2] for x in p], [x[3] for x in p], color=color, linewidth=1.0, alpha=0.7, zorder=2)
        ax.plot(a, mean, color=color, linewidth=1.6, solid_capstyle="round", solid_joinstyle="round",
                marker=MARKERS[i], markersize=6, markeredgecolor="white", markeredgewidth=1.0,
                label=name, zorder=3)
        ends.append((name, a[-1], mean[-1], color))

    ax.set_xticks(all_a)
    ax.set_xlabel("Concurrent agents (A)", color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_2, length=0)

    # Direct labels at the line ends, spread apart, with a leader when moved.
    lo, hi = ax.get_ylim()
    x_end = max(all_a)
    x_pad = (x_end - min(all_a)) * 0.04 or 0.5
    ys = _spread_labels([e[2] for e in ends], (hi - lo) * 0.055)
    for (name, xa, y, color), ly in zip(ends, ys):
        ax.plot([xa, x_end + x_pad * 0.6], [y, ly], color=AXIS, linewidth=0.7, zorder=1)
        ax.text(x_end + x_pad, ly, name, color=TEXT, va="center", fontsize=9)
    ax.set_xlim(min(all_a) - x_pad, x_end + x_pad * 6)

    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=_legend_cols(list(pts)), frameon=False,
              fontsize=9, labelcolor=TEXT, handlelength=1.8, borderaxespad=0.2)
    fig.suptitle(textwrap.fill(title, 88), x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="results .jsonl files from run.py --agents")
    p.add_argument("--out", required=True, help="path prefix, e.g. docs/runs/ttl-sweep-2")
    p.add_argument("--label", action="append", default=[], metavar="NAME=TEXT",
                   help="display name for a config name; repeatable")
    p.add_argument("--note", default="", help="added to each title, e.g. 'workload seed 1'")
    a = p.parse_args()
    labels = dict(x.split("=", 1) for x in a.label)
    data = load([f for f in a.files if not f.endswith(".workload.json")], labels)
    runs = {len(v) for by_a in data.values() for v in by_a.values()}
    spread = "mean of 1 run" if runs == {1} else "mean over runs, bars show min–max"
    for metric, (ylabel, _) in METRICS.items():
        path = f"{a.out}-{metric}.png"
        title = f"{ylabel.split(' (')[0]} vs agents ({spread}{', ' + a.note if a.note else ''})"
        plot(data, metric, path, title)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
