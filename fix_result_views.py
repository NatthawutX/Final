"""Copies of the fixed-light result CSVs under the method names and file layout
the manual and the slides already read.

Since 2026-10-04 sumo_env owns the light (own_light=True) and every model was
retrained under a `_fix` name (`MAPPO_independent_phase_300k_fix`,
`MAPPO_independent_phase_150k_fix_s100`, ...), so the old result files and the
new ones could sit side by side. The manual's tokens, manual_figures.py and
slides_figures.py were written against the old layout. Rather than rename every
token, this writes each new file a second time with the method names mapped
back - `_fix` dropped, and `_150k` dropped because 150k was the unsuffixed
budget in the old layout - to `<old name>_fixlight.csv`:

    results_fix_300k.csv            -> results_phase_300k_fixlight.csv  (seed 0 + no-RL, the main table)
                                    -> results_budget_300k_fixlight.csv (every 300k model and seed)
    results_budget_fix_150k.csv     -> results_phase_150k_fixlight.csv
    results_cyclic_fix_300k.csv     -> results_cyclic_300k_fixlight.csv
    results_junction_fix_300k.csv   -> results_junction_300k_fixlight.csv
    results_robustness_fix_300k.csv -> results_robustness_300k_fixlight.csv
    results_sensor_fix_300k.csv     -> results_sensor_300k_fixlight.csv
    results_demand_fix_x*.csv       -> results_demand_x*_fixlight.csv
    results_wasted_green_fix.csv    -> results_wasted_green_fixlight.csv

The `_fix` files stay the source of truth (the evaluator and the console read
them); rerun this after any of them changes. Files not produced yet are skipped.

    py fix_result_views.py
"""
import csv
import glob
import os
import re

SEED_REPLICATE = re.compile(r"_s\d+$")


def old_name(method):
    return method.replace("_fix", "").replace("_150k", "")


def rewrite(src, dst, keep=lambda m: True, column="method"):
    if not os.path.exists(src):
        print(f"   (skip {src}: not there yet)")
        return
    with open(src, newline="") as f:
        rows = list(csv.DictReader(f))
    out = [dict(r, **{column: old_name(r[column])}) for r in rows if keep(r[column])]
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(out)
    print(f">> {dst}  ({len(out)} rows, {len({r[column] for r in out})} methods)")


def main():
    rewrite("results_fix_300k.csv", "results_phase_300k_fixlight.csv",
            keep=lambda m: not SEED_REPLICATE.search(m))
    rewrite("results_fix_300k.csv", "results_budget_300k_fixlight.csv")
    rewrite("results_budget_fix_150k.csv", "results_phase_150k_fixlight.csv")
    rewrite("results_cyclic_fix_300k.csv", "results_cyclic_300k_fixlight.csv")
    for kind in ("junction", "robustness", "sensor"):
        rewrite(f"results_{kind}_fix_300k.csv", f"results_{kind}_300k_fixlight.csv")
    for src in sorted(glob.glob("results_demand_fix_x*.csv")):
        x = src[len("results_demand_fix_"):-len(".csv")]
        rewrite(src, f"results_demand_{x}_fixlight.csv")
    rewrite("results_wasted_green_fix.csv", "results_wasted_green_fixlight.csv", column="controller")


if __name__ == "__main__":
    main()
