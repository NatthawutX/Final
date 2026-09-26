"""Every phase-selection family, across training seeds.

One dot per trained model: MAPPO with ten independent per-junction actors, QMIX,
VDN (both also ten per-junction networks) and MAPPO with one shared actor, each
trained three times (--seed 0 / 100 / 200) in the phase-selection action space
and evaluated on the same 24 paired episodes. Blue = a separate brain per
junction, orange = the one shared brain.
Whiskers are 95% percentile-bootstrap intervals of the per-episode mean. The
vertical line is always-switch on the same episodes.

Reads only the result CSVs - nothing is re-simulated.

    py plot_seed_replicates.py            # writes fig_seed_replicates.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stats_tests import bootstrap_ci

OUT = "fig_seed_replicates.png"

FAMILIES = [  # (label, seed-0 method, architecture)
    ("MAPPO independent", "MAPPO_independent_phase", "ind"),
    ("QMIX",              "QMIX_phase",              "ind"),
    ("VDN",               "VDN_phase",               "ind"),
    ("MAPPO shared",      "MAPPO_shared_phase",      "sh"),
]
SEEDS = [(0, "results_phase.csv", ""),
         (100, "results_seeds_s100.csv", "_s100"),
         (200, "results_seeds_s200.csv", "_s200")]
RUNS = [(f"{fam}, seed {sd}", csv, method + sfx, arch)   # (label, csv, method, architecture)
        for fam, method, arch in FAMILIES for sd, csv, sfx in SEEDS]
PANELS = [("corridor_travel_time", 1.0, "Corridor travel time (s)"),
          ("network_total_delay", 1 / 3600.0, "Total network delay (veh-h)")]

# Reference palette, light mode, categorical slots 1-2 (documented as validated).
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
COLOR = {"ind": "#2a78d6", "sh": "#eb6834"}


def series(csv, method, metric, scale):
    d = pd.read_csv(csv)
    s = d[(d.method == method) & (d.metric == metric)].sort_values(["scenario", "seed"])
    if len(s) != 24:
        raise SystemExit(f"{csv}:{method}:{metric} has {len(s)} episodes, expected 24")
    return s.value.values * scale


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.2), sharey=True, facecolor=SURFACE)
    # rows top to bottom, a gap between families
    ypos = [len(RUNS) + 1.5 * (len(FAMILIES) - 1) - (i + (i // len(SEEDS)) * 1.5)
            for i in range(len(RUNS))]
    ytop = max(ypos) + 0.65

    print(f"{'model':<24}" + "".join(f"{p[2]:>34}" for p in PANELS))
    table = {r[0]: [] for r in RUNS}
    for ax, (metric, scale, title) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        ax.grid(True, axis="x", color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)

        ref = series("results_phase.csv", "Always-switch", metric, scale).mean()
        ax.axvline(ref, color=INK2, lw=1.0, zorder=1)
        ax.annotate("always-switch", (ref, ytop - 0.05), xytext=(-4, 0), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8, color=INK2)

        for (label, csv, method, arch), y in zip(RUNS, ypos):
            v = series(csv, method, metric, scale)
            m = v.mean()
            lo, hi = bootstrap_ci(v)
            ax.plot([lo, hi], [y, y], color=COLOR[arch], lw=2, solid_capstyle="round", zorder=2)
            # thin ring: the corridor CIs are only ~3 s wide, and a thick ring
            # cuts them into what reads as a dashed line
            ax.plot(m, y, "o", ms=7.5, color=COLOR[arch], mec=SURFACE, mew=0.9, zorder=3)
            table[label].append(f"{m:8.1f} [{lo:6.1f}, {hi:6.1f}]")
        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=14)
        ax.set_ylim(min(ypos) - 0.6, ytop + 0.5)

    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([r[0] for r in RUNS])
    for t, (_, _, _, arch) in zip(axes[0].get_yticklabels(), RUNS):
        t.set_color(INK)

    fig.suptitle("Three training seeds per family: all twelve models beat always-switch "
                 "on both metrics",
                 x=0.012, y=0.995, ha="left", fontsize=11.5, color=INK)
    fig.text(0.012, 0.955, "Phase-selection action space, 150k steps. Blue = a separate brain per junction, "
             "orange = one shared brain. One dot per trained model, "
             "mean of the same 24 paired episodes,\nwhiskers = 95% bootstrap CI. Lower is better.",
             ha="left", va="top", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT, dpi=200, facecolor=SURFACE)
    print()
    for label, cells in table.items():
        print(f"{label:<24}" + "".join(f"{c:>34}" for c in cells))
    print(f"\n>> {OUT}")


if __name__ == "__main__":
    main()
