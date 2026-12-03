#!/usr/bin/env python3
"""The chart of the time from the release to the first audio over the project
(docs/images/ttfa_progress.png), from the benchmark results in results/. Needs matplotlib, which
the project does not install:

    python3 tools/ttfa_chart.py

Only runs under the same conditions: the German benchmark (15 questions, released 300 ms after the
end of speech, decision 0008), without tools, the same metric (TTFA_ms: the first sample played).
Each step shows every run's median as a dot and the median and mean of all its turns; the dashed
line is the reference runtimes one after another (decision 0011)."""

import csv
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BASELINE = "2026-11-26-baseline-v1/baseline_v1.tsv"
STEPS = [
    ("Nov 25", "drafts while\nyou speak", ["2026-11-25-bench-v8/bench_v8_de_notools.tsv", "2026-11-25-bench-v8/bench_v8_de_notools_run2.tsv"]),
    ("Nov 26", "speaks before the\nsentence is done", ["2026-11-26-incremental/final_de_r1.tsv", "2026-11-26-incremental/final_de_r2.tsv"]),
    ("Nov 27", "leading silence\ncut, no pre-render", ["2026-11-27-final2/de_r1.tsv", "2026-11-27-final2/de_r2.tsv"]),
    ("Nov 27", "stale drafts\nverified earlier", ["2026-11-27-final3/de_r1.tsv", "2026-11-27-final3/de_r2.tsv"]),
    ("Nov 28", "transcripts\nevery 300 ms", ["2026-11-28-series/final_r1.tsv", "2026-11-28-series/final_r2.tsv"]),
    ("Nov 28", "start by the\nmodel's speed", ["2026-11-28-startlead/delead4_r1.tsv", "2026-11-28-startlead/delead4_r2.tsv"]),
    ("Nov 29", "longer drafting,\nfaster transcript", [f"2026-11-29-final5/de_r{r}.tsv" for r in range(1, 6)]),
    ("Nov 30", "starts before the\nlast word is done", [f"2026-12-01-final6/de_r{r}.tsv" for r in range(1, 6)]),
]
INK, MUTED, GRID, SURFACE, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#ffffff", "#257de0", "#f47230"


def turns(name: str) -> list[float]:
    with open(os.path.join(ROOT, "results", name)) as f:
        lines = f.read().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("turn\t"))   # the bench's notes come first
    rows = csv.DictReader(lines[start:], delimiter="\t")
    out = [float(r["TTFA_ms"]) for r in rows if (r["turn"] or "").isdigit()]
    if len(out) != 15 or min(out) <= 0:
        raise SystemExit(f"{name}: expected 15 turns with audio, found {len(out)} (least {min(out, default=0)} ms)")
    return out


def main() -> None:
    base = statistics.median(turns(BASELINE))
    runs = [[turns(f) for f in files] for _, _, files in STEPS]
    pooled = [[t for r in rs for t in r] for rs in runs]
    med, mean = [statistics.median(p) for p in pooled], [statistics.mean(p) for p in pooled]
    print(f"reference runtimes: median {base:.0f} ms")
    for (day, what, _), rs, a, b in zip(STEPS, runs, med, mean, strict=True):
        each = ", ".join(f"{statistics.median(r):.0f}" for r in rs)
        print(f"{day} {what!r}: {len(rs)} runs, median {a:.0f} ms (runs: {each}), mean {b:.0f} ms")

    x = range(len(STEPS))
    fig, ax = plt.subplots(figsize=(13, 6.4), dpi=130, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axhline(base, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(len(STEPS) - 0.55, base + 40, f"the reference runtimes, tuned, one after another: {base:.0f} ms", ha="right", color=MUTED)
    ax.plot(x, mean, color=ORANGE, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, zorder=3, label="mean of all turns")
    ax.plot(x, med, color=BLUE, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, zorder=4, label="median of all turns")
    dots = [(i, statistics.median(r)) for i, rs in enumerate(runs) for r in rs]
    ax.scatter([d[0] + 0.12 for d in dots], [d[1] for d in dots], s=26, facecolor=SURFACE, edgecolor=BLUE, lw=1.2, zorder=5, label="median of each run")
    for i in (0, 1, len(STEPS) - 1):
        ax.annotate(f"{med[i]:.0f} ms", (i, med[i]), xytext=(0, -18 if i == len(STEPS) - 1 else -22), textcoords="offset points", ha="center", color=INK, fontsize=11)
    ax.set_xticks(list(x), [f"{day}\n{what}" for day, what, _ in STEPS], fontsize=9.5, color=INK)
    ax.set_xlim(-0.45, len(STEPS) - 0.5)
    ax.set_ylim(0, 3000)
    ax.set_yticks(range(0, 3001, 500), ["0"] + [f"{v / 1000:g} s" for v in range(500, 3001, 500)], color=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.86), frameon=False, labelcolor=INK)
    fig.text(0.06, 0.945, "From the release of the button to the first audio of the answer", fontsize=16, fontweight="bold", color=INK)
    fig.text(0.06, 0.9, "pi5peak on a Raspberry Pi 5, German benchmark, 15 spoken questions a run, November 2026", fontsize=11, color=MUTED)
    fig.text(0.06, 0.02, "First audio: the first sample played. Until the leading silence was cut (Nov 27), the voice began 120 to 200 ms after it, "
             "since then about 30 ms.", fontsize=8.5, color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.17)
    out = os.path.join(ROOT, "..", "docs", "images", "ttfa_progress.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)


if __name__ == "__main__":
    main()
