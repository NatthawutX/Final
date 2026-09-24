"""Learning curves: held-out evaluation score during training, cyclic vs phase.

Reads only the training logs (logs_mappo/<run>/train_log.csv and
logs_vdn/<run>/train_log.csv) - nothing is re-simulated. Every point is the
score training itself used to choose checkpoints: the v1 local reward on the
held-out EVAL_SEEDS, one episode per scenario. That is the same yardstick for
every run regardless of its reward mode, reward profile or action space, so the
panels share one y-axis on purpose.

The dot on each line marks the best eval - the checkpoint that per_agent/ was
exported from and that every reported number refers to. Training-seed replicates
of a phase run (<run>_s<seed>) are drawn as thin lines when their logs exist.

    py plot_learning_curves.py            # writes fig_learning_curves.png
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = "fig_learning_curves.png"

# (panel title, log dir, cyclic run, phase run)
FAMILIES = [
    ("MAPPO independent (local)", "logs_mappo", "MAPPO_independent", "MAPPO_independent_phase"),
    ("MAPPO shared (local)", "logs_mappo", "MAPPO_shared", "MAPPO_shared_phase"),
    ("MAPPO mixed", "logs_mappo", "MAPPO_mixed", "MAPPO_mixed_phase"),
    ("MAPPO team", "logs_mappo", "MAPPO_team", "MAPPO_team_phase"),
    ("VDN", "logs_vdn", "VDN", "VDN_phase"),
    ("QMIX", "logs_vdn", "QMIX", "QMIX_phase"),
]

# Reference palette, light mode: categorical slots 1-2, which the palette
# documents as validated all-pairs (worst CVD dE 9.2, normal-vision 24.0).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e1"
PHASE = "#2a78d6"      # slot 1, blue
CYCLIC = "#eb6834"     # slot 2, orange


def load_eval(log_dir, run):
    path = os.path.join(log_dir, run, "train_log.csv")
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path).dropna(subset=["eval_score"])
    return d[["global_step", "eval_score"]].reset_index(drop=True)


def draw(ax, d, color, lw, alpha=1.0, best=True):
    x = d.global_step / 1000.0
    ax.plot(x, d.eval_score, color=color, lw=lw, alpha=alpha,
            solid_joinstyle="round", solid_capstyle="round", zorder=3)
    if not best:
        return None
    i = d.eval_score.idxmax()
    bx, by = d.global_step[i] / 1000.0, d.eval_score[i]
    # >= 8px marker with a 2px surface ring, so it stays legible on the line
    ax.plot(bx, by, "o", ms=6.5, color=color, mec=SURFACE, mew=1.6, zorder=5)
    return bx, by


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.6), sharex=True, sharey=True,
                             facecolor=SURFACE)

    rows = []
    for ax, (title, log_dir, cyc_run, ph_run) in zip(axes.flat, FAMILIES):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)

        cyc, ph = load_eval(log_dir, cyc_run), load_eval(log_dir, ph_run)

        # training-seed replicates of the phase run, if any have been trained
        for rep in sorted(glob.glob(os.path.join(log_dir, ph_run + "_s*", "train_log.csv"))):
            r = load_eval(log_dir, os.path.basename(os.path.dirname(rep)))
            if r is not None and len(r):
                draw(ax, r, PHASE, lw=0.9, alpha=0.45, best=False)
                rows.append((title, os.path.basename(os.path.dirname(rep)),
                             r.eval_score.max(), None, r.eval_score.iloc[-1]))

        for d, color, run in ((cyc, CYCLIC, cyc_run), (ph, PHASE, ph_run)):
            if d is None or not len(d):
                continue
            bx, by = draw(ax, d, color, lw=1.6)
            ax.annotate(f"{by:.0f}".replace("-", "−"), (bx, by), xytext=(0, 7), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color=INK2, zorder=6)
            rows.append((title, run, by, bx, d.eval_score.iloc[-1]))

        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=6)

    for ax in axes[1]:
        ax.set_xlabel("training steps (thousands)")
    for ax in axes[:, 0]:
        ax.set_ylabel("held-out eval score  (higher is better)")

    handles = [plt.Line2D([], [], color=PHASE, lw=1.6, label="phase selection  (action = which green phase)"),
               plt.Line2D([], [], color=CYCLIC, lw=1.6, label="cyclic  (extend / advance to next phase)"),
               plt.Line2D([], [], color=INK2, lw=0, marker="o", ms=6, mec=SURFACE,
                          label="best eval = the checkpoint deployed and reported")]
    if any(r[3] is None for r in rows):
        handles.insert(1, plt.Line2D([], [], color=PHASE, lw=0.9, alpha=0.45,
                                     label="phase, other training seeds"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.935),
               ncol=len(handles), frameon=False, fontsize=8.5, labelcolor=INK2,
               handlelength=2.2, columnspacing=1.6)

    fig.suptitle("Held-out evaluation during training: every family learns more in the phase-selection action space",
                 x=0.055, y=0.995, ha="left", fontsize=12, color=INK)
    fig.text(0.055, 0.955, "Same yardstick for every run: v1 local reward on the held-out "
             "EVAL_SEEDS (777001-3), one episode per scenario. 150k steps each.",
             ha="left", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0.03, 0, 1, 0.915))
    fig.savefig(OUT, dpi=200, facecolor=SURFACE)
    print(f">> {OUT}")

    # table view of what the figure shows
    print(f"\n{'family':<28}{'run':<34}{'best':>8}{'at step':>10}{'final':>9}")
    for title, run, best, at, final in rows:
        at_s = f"{at * 1000:>10.0f}" if at is not None else f"{'-':>10}"
        print(f"{title:<28}{run:<34}{best:>8.1f}{at_s}{final:>9.1f}")


if __name__ == "__main__":
    main()
