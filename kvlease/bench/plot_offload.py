"""Plot throughput against CPU offload size (--kv-offloading-size GiB).

One line per config label at the mean over its runs at each size, with a thin
min–max bar. Runs without offloading (e.g. stock) are drawn as a flat dashed
line at their mean, with a shaded min–max band. Config names are mapped to
labels with --label; give the configs of one line the same label.

Usage (repo root; needs the plots extra):
    python -m kvlease.bench.plot_offload --out docs/runs/offload-pressure-throughput.png \\
        --label llama8b-awq-1024=Stock --label llama8b-awq-1024-offload2="Stock + offload" ... \\
        results/ov-stock-exp-a12-p*.jsonl results/op-*-a12-p*.jsonl
"""

from __future__ import annotations

import argparse
import textwrap
from collections import defaultdict

from kvlease.bench.metrics import summarize
from kvlease.bench.plots import AXIS, GRID, MARKERS, SERIES, TEXT, TEXT_2, _legend_cols, _spread_labels, run_record


def load(paths: list[str], labels: dict[str, str]) -> tuple[dict[str, dict[float, list[float]]], dict[str, list[float]]]:
    """({label: {size GiB: [throughput]}}, {label: [throughput]} for runs without offloading)."""
    lines: dict[str, dict[float, list[float]]] = {}
    flat: dict[str, list[float]] = {}
    for p in paths:
        run = run_record(p)
        name = labels.get(run["name"], run["name"])
        s = summarize(p)
        thr = s["throughput_jobs_per_s"]
        size = (s.get("run") or {}).get("kv_offloading_size")
        if size:
            lines.setdefault(name, defaultdict(list))[float(size)].append(thr)
        else:
            flat.setdefault(name, []).append(thr)
    return lines, flat


def plot(lines, flat, path: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(lines) + len(flat) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} configs per plot")
    sizes = sorted({s for by in lines.values() for s in by})
    plt.rcParams.update({"font.size": 10, "font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
    ends, names, i = [], [], 0
    for name, xs in flat.items():
        color, mean = SERIES[i], sum(xs) / len(xs)
        x0, x1 = min(sizes) / 2 ** 0.3, max(sizes)  # stop at the last size, clear of the labels
        ax.fill_between([x0, x1], min(xs), max(xs), color=color, alpha=0.10, linewidth=0, zorder=1)
        ax.plot([x0, x1], [mean, mean], color=color, linewidth=1.6, linestyle=(0, (4, 2)), label=name, zorder=2)
        ends.append((name, max(sizes), mean))
        names.append(name)
        i += 1
    for name, by in lines.items():
        color = SERIES[i]
        xs = sorted(by)
        mean = [sum(by[s]) / len(by[s]) for s in xs]
        ax.vlines(xs, [min(by[s]) for s in xs], [max(by[s]) for s in xs], color=color, linewidth=1.0, alpha=0.7, zorder=2)
        ax.plot(xs, mean, color=color, linewidth=1.6, marker=MARKERS[i], markersize=6, markeredgecolor="white",
                markeredgewidth=1.0, label=name, zorder=3)
        ends.append((name, xs[-1], mean[-1]))
        names.append(name)
        i += 1

    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s:g}" for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("CPU offload size (GiB, --kv-offloading-size)", color=TEXT_2)
    ax.set_ylabel("Throughput (jobs/s)", color=TEXT_2)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_2, length=0)

    lo, hi = ax.get_ylim()
    x_end = max(sizes)
    lx = x_end * 2 ** 0.25  # label column, a quarter octave right of the last size
    ys = _spread_labels([e[2] for e in ends], (hi - lo) * 0.055)
    for (name, xa, y), ly in zip(ends, ys):
        ax.plot([xa, x_end * 2 ** 0.15], [y, ly], color=AXIS, linewidth=0.7, zorder=1)
        ax.text(lx, ly, name, color=TEXT, va="center", fontsize=9)
    ax.set_xlim(min(sizes) / 2 ** 0.3, x_end * 2 ** 2.2)

    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=_legend_cols(names), frameon=False,
              fontsize=9, labelcolor=TEXT, handlelength=1.8, borderaxespad=0.2)
    fig.suptitle(textwrap.fill(title, 88), x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="results .jsonl files from run.py --agents")
    p.add_argument("--out", required=True, help="PNG path")
    p.add_argument("--label", action="append", default=[], metavar="NAME=TEXT",
                   help="display name for a config name; repeatable")
    p.add_argument("--note", default="", help="added to the title")
    a = p.parse_args()
    lines, flat = load(a.files, dict(x.split("=", 1) for x in a.label))
    title = f"Throughput vs CPU offload size (mean over runs, bars and band show min–max{', ' + a.note if a.note else ''})"
    plot(lines, flat, a.out, title)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
