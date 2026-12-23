"""The five figures of docs/results.md, made from the raw results files.

    agents.png     throughput vs concurrent agents: stock, fixed T = 2 + reorder,
                   stock + CPU offload (overnight-1, offload-highload)
    ablation.png   throughput of stock, pin only, reorder only, pin + reorder
                   at A = 8 and 12 (ablation-1)
    offload.png    throughput vs CPU offload size at A = 12 (offload-pressure,
                   overnight-1, offload-aware-1)
    reload.png     TTFT for a GPU hit, a CPU reload and a cold prefill vs history
                   length (reload-bench)
    queue.png      job time of stock, fixed T = 2 + reorder and adaptive + reorder
                   with the queueing term off and on, at A = 12 and 16 (adaptive-queue-1)

Every point is the mean over pause seeds 1-3 (5 repeats for reload.png, median)
with a min-max bar. Figures have a white background so they read the same in
GitHub's light and dark themes.

Usage (repo root; needs the plots extra). DIR must hold the run files under
their lab names: ov-*, oh-*, op-*, abl-* and reload-bench.jsonl from the main
checkout's results, oa-* and aq-* from the offload-aware and queue term worktrees':
    python -m kvlease.bench.plot_results --results DIR --out docs/plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kvlease.bench.metrics import summarize
from kvlease.bench.plots import AXIS, GRID, MARKERS, SERIES, TEXT, TEXT_2, _spread_labels

SEEDS = (1, 2, 3)


def stats(xs: list[float]) -> tuple[float, float, float]:
    """(mean, min, max)."""
    return sum(xs) / len(xs), min(xs), max(xs)


def throughput(results: Path, pattern: str) -> tuple[float, float, float]:
    """Mean, min and max throughput over pause seeds 1-3; pattern has a {P}."""
    return stats([summarize(results / pattern.format(P=p))["throughput_jobs_per_s"] for p in SEEDS])


def job_time(results: Path, pattern: str) -> tuple[float, float, float]:
    """Mean, min and max over pause seeds 1-3 of each run's mean job time; pattern has a {P}."""
    return stats([summarize(results / pattern.format(P=p))["jct_s"]["mean"] for p in SEEDS])


# (label, [(x, file pattern)]) per line. Patterns are relative to --results.
AGENT_LINES = [
    ("Stock", [(6, "ov-stock-exp-a6-p{P}.jsonl"), (8, "ov-stock-exp-a8-p{P}.jsonl"),
               (12, "ov-stock-exp-a12-p{P}.jsonl"), (16, "ov-stock-exp-a16-p{P}.jsonl"),
               (24, "oh-stock-a24-p{P}.jsonl")]),
    ("Pin T = 2 s + reorder", [(6, "ov-c2s-exp-a6-p{P}.jsonl"), (8, "ov-c2s-exp-a8-p{P}.jsonl"),
                               (12, "ov-c2s-exp-a12-p{P}.jsonl"), (16, "ov-c2s-exp-a16-p{P}.jsonl")]),
    ("Stock + CPU offload 20 GiB", [(8, "ov-stock-off-exp-a8-p{P}.jsonl"), (12, "ov-stock-off-exp-a12-p{P}.jsonl"),
                                    (16, "oh-stock-off-a16-p{P}.jsonl"), (24, "oh-stock-off-a24-p{P}.jsonl")]),
]
ABLATION_GROUPS = [("A = 8 (T = 1 s)", 8, "1"), ("A = 12 (T = 0.5 s)", 12, "0.5")]
ABLATION_BARS = [("Stock", "abl-stock-a{A}-p{{P}}.jsonl"), ("Pin only", "abl-pin-t{T}-a{A}-p{{P}}.jsonl"),
                 ("Reorder only", "abl-reorder-a{A}-p{{P}}.jsonl"),
                 ("Pin + reorder", "abl-pinreorder-t{T}-a{A}-p{{P}}.jsonl")]
OFFLOAD_STOCK = "ov-stock-exp-a12-p{P}.jsonl"
OFFLOAD_LINES = [
    ("Stock + offload", [(2, "op-stock-off2-a12-p{P}.jsonl"), (4, "op-stock-off4-a12-p{P}.jsonl"),
                         (8, "op-stock-off8-a12-p{P}.jsonl"), (16, "op-stock-off16-a12-p{P}.jsonl"),
                         (20, "ov-stock-off-exp-a12-p{P}.jsonl")]),
    ("Pin T = 2 s + reorder + offload", [(2, "op-pin-off2-a12-p{P}.jsonl"), (4, "op-pin-off4-a12-p{P}.jsonl"),
                                         (8, "op-pin-off8-a12-p{P}.jsonl"), (16, "op-pin-off16-a12-p{P}.jsonl"),
                                         (20, "oa-t2-off-a12-p{P}.jsonl")]),
    ("Adaptive + reorder + offload (auto)", [(2, "oa-adapt-off2-a12-p{P}.jsonl"), (20, "oa-adapt-off-a12-p{P}.jsonl")]),
]
# Measured at 2 and 20 GiB only, so its two points are not joined.
UNJOINED = {"Adaptive + reorder + offload (auto)"}
QUEUE_AGENTS = (12, 16)
QUEUE_BARS = [("Stock", "aq-stock-a{A}-p{{P}}.jsonl"), ("Pin T = 2 s + reorder", "aq-t2-a{A}-p{{P}}.jsonl"),
              ("Adaptive + reorder, term off", "aq-qoff-a{A}-p{{P}}.jsonl"),
              ("Adaptive + reorder, term on", "aq-qon-a{A}-p{{P}}.jsonl")]
RELOAD_CASES = [("Cold prefill (recompute)", "cold"), ("CPU reload", "cpu_reload"), ("GPU hit", "gpu_hit")]


def _style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_2, length=0)


def _figure(plt, title: str, note: str):
    plt.rcParams.update({"font.size": 10, "font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
    fig.text(0.01, 0.965, title, ha="left", va="center", color=TEXT, fontsize=11)
    fig.text(0.01, 0.915, note, ha="left", va="center", color=TEXT_2, fontsize=8.5)
    return fig, ax


def _save(fig, path: Path) -> None:
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, facecolor="white")


def _lines(ax, lines: list[tuple[str, list[tuple[float, tuple[float, float, float]]]]], start: int = 0) -> list:
    """Lines with min-max bars; returns (name, last x, last mean) for the end labels.

    A line named in UNJOINED is drawn as markers only: its points are not neighbours."""
    ends = []
    for i, (name, pts) in enumerate(lines, start):
        xs = [x for x, _ in pts]
        ms = [m for _, (m, _, _) in pts]
        ax.vlines(xs, [lo for _, (_, lo, _) in pts], [hi for _, (_, _, hi) in pts], color=SERIES[i], linewidth=1.2, zorder=2)
        ax.plot(xs, ms, color=SERIES[i], linewidth=2, linestyle="none" if name in UNJOINED else "-", marker=MARKERS[i], markersize=7, markeredgecolor="white",
                markeredgewidth=1.0, label=name, zorder=3)
        ends.append((name, xs[-1], ms[-1]))
    return ends


def _end_labels(ax, ends, x_text: float, gap: float, log: bool = False) -> None:
    import math

    ys = [math.log10(y) if log else y for _, _, y in ends]
    spread = _spread_labels(ys, gap)
    for (name, xa, y), ly in zip(ends, spread):
        ly = 10 ** ly if log else ly
        ax.plot([xa, x_text], [y, ly], color=AXIS, linewidth=0.7, zorder=1)
        ax.text(x_text, ly, " " + name, color=TEXT, va="center", fontsize=9)


def plot_agents(plt, results: Path, path: Path) -> None:
    fig, ax = _figure(plt, "Throughput vs concurrent agents",
                      "Llama 3.1 8B AWQ, 1,024 KV blocks (16,384 tokens), exponential pauses; "
                      "mean of pause seeds 1–3, bars show min–max")
    lines = [(n, [(a, throughput(results, f)) for a, f in pts]) for n, pts in AGENT_LINES]
    ends = _lines(ax, lines)
    ax.set_xticks([6, 8, 12, 16, 24])
    ax.set_xlim(5, 34)
    ax.set_ylim(0, 0.7)
    _end_labels(ax, ends, 25, 0.045)
    _style(ax, "Concurrent agents (A)", "Throughput (jobs/s)")
    _save(fig, path)


def plot_ablation(plt, results: Path, path: Path) -> None:
    fig, ax = _figure(plt, "Pin and reorder, separately and together",
                      "Llama 3.1 8B AWQ, 1,024 KV blocks, no offload; mean of pause seeds 1–3, bars show min–max")
    width = 0.19
    for j, (name, pat) in enumerate(ABLATION_BARS):
        for g, (_, a, t) in enumerate(ABLATION_GROUPS):
            m, lo, hi = throughput(results, pat.format(A=a, T=t))
            x = g + (j - 1.5) * (width + 0.02)
            ax.bar(x, m, width, color=SERIES[j], label=name if g == 0 else None, zorder=2)
            ax.vlines(x, lo, hi, color=TEXT, linewidth=1.0, zorder=3)
            ax.text(x, hi + 0.008, f"{m:.3f}", ha="center", va="bottom", color=TEXT, fontsize=8)
    ax.set_xticks(range(len(ABLATION_GROUPS)))
    ax.set_xticklabels([g for g, _, _ in ABLATION_GROUPS])
    ax.set_ylim(0, 0.55)
    ax.legend(loc="upper right", ncol=4, frameon=False, fontsize=9, labelcolor=TEXT, handlelength=1.2,
              bbox_to_anchor=(1.0, 1.0))
    _style(ax, "", "Throughput (jobs/s)")
    _save(fig, path)


def plot_offload(plt, results: Path, path: Path) -> None:
    fig, ax = _figure(plt, "Throughput vs CPU offload size, A = 12",
                      "Llama 3.1 8B AWQ, 1,024 KV blocks, exponential pauses; "
                      "mean of pause seeds 1–3, bars and band show min–max")
    m, lo, hi = throughput(results, OFFLOAD_STOCK)
    ax.fill_between([1.7, 20], lo, hi, color=SERIES[0], alpha=0.12, linewidth=0, zorder=1)
    ax.plot([1.7, 20], [m, m], color=SERIES[0], linewidth=2, linestyle=(0, (4, 2)), zorder=2)
    lines = [(n, [(s, throughput(results, f)) for s, f in pts]) for n, pts in OFFLOAD_LINES]
    ends = [("Stock (no offload)", 20, m)] + _lines(ax, lines, start=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 20])
    ax.set_xticklabels(["2", "4", "8", "16", "20"])
    ax.minorticks_off()
    ax.set_xlim(1.7, 60)
    ax.set_ylim(0, 0.7)
    _end_labels(ax, ends, 22, 0.045)
    _style(ax, "CPU offload size (GiB, --kv-offloading-size)", "Throughput (jobs/s)")
    _save(fig, path)


def plot_reload(plt, results: Path, path: Path) -> None:
    summary = next(r for r in map(json.loads, (results / "reload-bench.jsonl").read_text().splitlines())
                   if r.get("record") == "summary")
    fig, ax = _figure(plt, "Time to first token: GPU hit, CPU reload and cold prefill",
                      "Llama 3.1 8B AWQ, stock vLLM 0.31.0, 20 GiB CPU offload; "
                      "median of 5 repeats, bars show min–max")
    lines = []
    for name, key in RELOAD_CASES:
        pts = [(L["prompt_tokens"]["median"], tuple(1000 * L[key][k] for k in ("median", "min", "max")))
               for L in summary["lengths"]]
        lines.append((name, pts))
    ends = _lines(ax, lines)
    ax.set_xscale("log")
    ax.set_yscale("log")
    xs = [L["prompt_tokens"]["median"] for L in summary["lengths"]]
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:,}" for x in xs])
    ax.set_yticks([10, 30, 100, 300, 1000, 3000])
    ax.set_yticklabels(["10", "30", "100", "300", "1,000", "3,000"])
    ax.minorticks_off()
    ax.set_xlim(800, 60000)
    ax.set_ylim(10, 6000)
    _end_labels(ax, ends, 19000, 0.12, log=True)
    _style(ax, "History length (prompt tokens)", "Time to first token (ms, log scale)")
    _save(fig, path)


def plot_queue(plt, results: Path, path: Path) -> None:
    fig, ax = _figure(plt, "Job time with the queueing term off and on (lower is better)",
                      "Llama 3.1 8B AWQ, 1,024 KV blocks, no offload, exponential pauses; "
                      "mean of pause seeds 1–3, bars show min–max")
    width = 0.19
    for j, (name, pat) in enumerate(QUEUE_BARS):
        for g, a in enumerate(QUEUE_AGENTS):
            m, lo, hi = job_time(results, pat.format(A=a))
            x = g + (j - 1.5) * (width + 0.02)
            ax.bar(x, m, width, color=SERIES[j], label=name if g == 0 else None, zorder=2)
            ax.vlines(x, lo, hi, color=TEXT, linewidth=1.0, zorder=3)
            ax.text(x, hi + 0.6, f"{m:.1f}", ha="center", va="bottom", color=TEXT, fontsize=8)
    ax.set_xticks(range(len(QUEUE_AGENTS)))
    ax.set_xticklabels([f"A = {a}" for a in QUEUE_AGENTS])
    ax.set_ylim(0, 60)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9, labelcolor=TEXT, handlelength=1.2)
    _style(ax, "", "Mean job time (s)")
    _save(fig, path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="directory with the raw run files")
    p.add_argument("--out", required=True, help="output directory, e.g. docs/plots")
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("agents", plot_agents), ("ablation", plot_ablation), ("offload", plot_offload),
                     ("reload", plot_reload), ("queue", plot_queue)):
        fn(plt, results, out / f"{name}.png")
        plt.close("all")
        print(f"wrote {out / name}.png")


if __name__ == "__main__":
    main()
