"""Step 4 dashboard: compare the four G03 versions on dev.

    python scripts/dashboard.py            # writes report/figures/dashboard.png and report/dashboard_data.csv

Read-only over results/ and traces/. Point estimates and 95% CIs come from the
unchanged harness.summarize functions (same seed-averaging and the same paired
bootstrap, rng seed 0, 1000 resamples), so the numbers match
`python -m harness.summarize`. Only the four 2x2 configs are read.
"""
from __future__ import annotations

import csv
import glob
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.common import load_config  # noqa: E402
from harness.metrics import aggregate  # noqa: E402
from harness.summarize import load, summarize_config  # noqa: E402

GROUP, SPLIT = "G03", "dev"
CONFIGS = ["M0+A0", "M2+A0", "M0+A1", "M2+A1"]
LABELS = {"M0+A0": "M0+A0  baseline", "M2+A0": "M2+A0  memory", "M0+A1": "M0+A1  training", "M2+A1": "M2+A1  both"}


def bootstrap_stats():
    cfg = load_config()
    data = {c: v for c, v in load(GROUP, SPLIT).items() if c in CONFIGS}
    missing = [c for c in CONFIGS if c not in data or len(data[c]) != 3]
    if missing:
        raise SystemExit(f"need 3 seeds for every config, missing: {missing}")
    w = cfg["scoring"]["weights"]
    base_tok = sum(aggregate(r, w)["tokens_per_turn"] for r in data["M0+A0"].values()) / 3
    rng = random.Random(0)
    sessions = sorted({r["session_id"] for sr in data.values() for rows in sr.values() for r in rows})
    picks = [[rng.choice(sessions) for _ in sessions] for _ in range(1000)]
    return data, {c: summarize_config(data[c], w, base_tok, picks) for c in CONFIGS}


def latency_and_flags(data):
    w = load_config()["scoring"]["weights"]
    out = {}
    for c in CONFIGS:
        p50s = [aggregate(rows, w)["latency_p50_ms"] / 1000 for rows in data[c].values()]  # harness definition
        flagged = total = 0
        for tf in glob.glob(str(ROOT / f"traces/{GROUP}_{c}_{SPLIT}_s*.jsonl")):
            for line in open(tf, encoding="utf-8"):
                sp = json.loads(line)
                if sp["name"] == "cite_check":
                    total += 1
                    flagged += sp["attributes"].get("n_ungrounded", 0) > 0
        out[c] = {"lat_mean": statistics.mean(p50s), "lat_min": min(p50s), "lat_max": max(p50s),
                  "flag_rate": flagged / total, "flag_n": flagged, "flag_total": total}
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, res = bootstrap_stats()
    extra = latency_and_flags(data)

    rows = []
    for c in CONFIGS:
        pt, ci, _ = res[c]
        e = extra[c]
        rows.append({"config": c,
                     "score": pt["score"], "score_lo": ci["score"][0], "score_hi": ci["score"][1],
                     "accuracy": pt["accuracy"], "accuracy_lo": ci["accuracy"][0], "accuracy_hi": ci["accuracy"][1],
                     "citation_f1": pt["citation_f1"], "citation_f1_lo": ci["citation_f1"][0], "citation_f1_hi": ci["citation_f1"][1],
                     "tokens_per_turn": pt["tokens_per_turn"], "tokens_lo": ci["tokens_per_turn"][0], "tokens_hi": ci["tokens_per_turn"][1],
                     "latency_p50_s_mean": e["lat_mean"], "latency_p50_s_min": e["lat_min"], "latency_p50_s_max": e["lat_max"],
                     "cite_flag_rate": e["flag_rate"], "cite_flagged_turns": e["flag_n"], "traced_turns": e["flag_total"]})

    (ROOT / "report/figures").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "report/dashboard_data.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    INK, INK2, GRID, BASE, OURS = "#191919", "#666666", "#e6e6e6", "#9c9c9c", "#257de0"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
    panels = [
        ("Composite score (0-100)", "score", "score_lo", "score_hi", "{:.1f}", (0, 100)),
        ("Accuracy", "accuracy", "accuracy_lo", "accuracy_hi", "{:.2f}", (0, 1)),
        ("Citation F1", "citation_f1", "citation_f1_lo", "citation_f1_hi", "{:.2f}", (0, 1)),
        ("Tokens per turn (lower is better)", "tokens_per_turn", "tokens_lo", "tokens_hi", "{:.0f}", None),
        ("Median latency, s (lower is better)", "latency_p50_s_mean", "latency_p50_s_min", "latency_p50_s_max", "{:.1f}", None),
        ("Turns with a citation removed by\nthe citation checker (lower is better)", "cite_flag_rate", None, None, "{:.1%}", None),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), facecolor="white")
    ys = list(range(len(CONFIGS)))[::-1]
    for ax, (title, k, lo, hi, fmt, lim) in zip(axes.flat, panels):
        vals = [r[k] for r in rows]
        colors = [BASE if r["config"] == "M0+A0" else OURS for r in rows]
        ax.barh(ys, vals, height=0.55, color=colors, edgecolor="white", linewidth=2, zorder=2)
        top = max(r[hi] if hi else r[k] for r in rows)
        if lo:
            ax.errorbar(vals, ys, xerr=[[v - r[lo] for v, r in zip(vals, rows)], [r[hi] - v for v, r in zip(vals, rows)]],
                        fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
        for y, v, r in zip(ys, vals, rows):
            ax.text((r[hi] if hi else v) + top * 0.02, y, fmt.format(v), va="center", fontsize=9, color=INK)
        ax.set_yticks(ys, [LABELS[r["config"]] for r in rows])
        ax.set_xlim(*(lim if lim else (0, top * 1.22)))
        if lim:
            ax.set_xlim(lim[0], lim[1] * 1.1)
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
        ax.grid(axis="x", color=GRID, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="y", length=0)
        if k == "cite_flag_rate":
            from matplotlib.ticker import PercentFormatter
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.suptitle("QanoonArena G03 - four versions on the dev set (100 scored turns x 3 seeds)",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, 0.005,
             "Bars: mean of seeds 13, 42, 2026. Whiskers: paired bootstrap 95% CI over sessions (harness.summarize); "
             "latency whiskers = min-max of per-seed medians. Citation-checker rate counts all traced turns (241 per run).",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(ROOT / "report/figures/dashboard.png", dpi=160)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
