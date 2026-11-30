"""Cost-reliability frontier (UMa): CALM swept over rho_C against the
baselines and the TS 38.304 cell-edge relaxation swept over s-SearchThresholdP."""

import json
import os

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calm import Config, Algorithm1

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.linewidth": 0.8, "figure.dpi": 200})


def run(policy, n_seeds, **overrides):
    """Mean and 95% CI (`<key>_ci`) of every KPI over seeds 0..n_seeds-1."""
    summaries = [Algorithm1(Config(seed=seed, **overrides), policy).run() for seed in range(n_seeds)]
    t_value = stats.t.ppf(0.975, n_seeds - 1)
    result = {}
    for key in summaries[0]:
        values = np.array([s[key] for s in summaries])
        result[key] = values.mean()
        result[key + "_ci"] = t_value * values.std(ddof=1) / np.sqrt(n_seeds)
    return result


N_SEEDS = 50
UMA = dict(scenario_type="uma")
RHO_C_VALUES = [0.1, 0.5, 1.0, 2.0, 4.0]
THRESHOLDS_DB = [-2.0, 0.0, 2.0, 4.0, 8.0, 12.0, 16.0]
CACHE = "pareto_points.json"   # simulated points (50 seeds take a while)


def operating_point(policy, **overrides):
    r = run(policy, N_SEEDS, **overrides)
    return r["ue_ctrl_cost_per_ueslot"], 100 * r["fail_prob"]


def compute_points():
    print(f"computing points ({N_SEEDS} seeds) ...")
    points = {"A3-CHO": [operating_point("a3_cho", **UMA)],
              "Predictor-only": [operating_point("predictor_only", **UMA)],
              "PCHO": [operating_point("pcho", pcho_pred_horizon=4, **UMA)],
              "RRM-only": [operating_point("blaster_only", **UMA)],
              "CALM (reactive)": [operating_point("calm", rho_C=rho_C, **UMA) for rho_C in RHO_C_VALUES],
              "CALM (proactive)": [operating_point("calm_lookahead", rho_C=rho_C, **UMA) for rho_C in RHO_C_VALUES],
              # cell-edge-only relaxation: the meaningful standard knob (the low-mobility
              # AND cell-edge variant is degenerate under realistic UE dynamics)
              "38.840 relax.": [operating_point("a3_cho_38840", s_search_thresh_p_db=threshold_db,
                                                relax_use_low_mobility=False, relax_use_cell_edge=True, **UMA)
                                for threshold_db in THRESHOLDS_DB]}
    json.dump(points, open(CACHE, "w"))
    return points


def dominated(point, others):
    """True if some point in `others` is <= point on both cost and fail (and < on one)."""
    cost, fail = point
    return any((c <= cost and f <= fail) and (c < cost or f < fail) for c, f in others)


def frontier(series_name):
    """CALM operating points not dominated by the standard relaxation."""
    kept = [p for p in points[series_name] if not dominated(p, relaxation_points)]
    dropped = [p for p in points[series_name] if dominated(p, relaxation_points)]
    if dropped:
        print(f"  {series_name}: dropped {len(dropped)} dominated point(s): "
              + " ".join(f"({c:.2f},{f:.3f})" for c, f in dropped))
    return np.array(sorted(kept))


if os.path.exists(CACHE):
    print(f"reusing {CACHE}")
    points = json.load(open(CACHE))
else:
    points = compute_points()
relaxation_points = np.array(points["38.840 relax."])
relaxation_points = relaxation_points[relaxation_points[:, 0].argsort()]

fig, ax = plt.subplots(figsize=(3.45, 2.6))
for series, linestyle in [(frontier("CALM (reactive)"), "-"), (frontier("CALM (proactive)"), "--"),
                          (relaxation_points, "-.")]:
    ax.plot(series[:, 0], series[:, 1], linestyle=linestyle, marker="o", color="black", linewidth=0.65,
            markersize=3, markerfacecolor="white", markeredgecolor="black", markeredgewidth=0.6)
# A3-CHO and PCHO are single simulated configs: same open circle, named by annotation
# (Predictor-only overlaps PCHO and RRM-only is an off-frontier outlier; both live in
# the per-scheme bars / Table II instead, keeping this panel clean)
for name in ("A3-CHO", "PCHO"):
    cost, fail_pct = points[name][0]
    ax.plot([cost], [fail_pct], linestyle="None", marker="o", markersize=3, markerfacecolor="white",
            markeredgecolor="black", markeredgewidth=0.6, color="black")
    ax.annotate(name, (cost, fail_pct), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=6)
ax.set_xscale("log")
ax.set_xlim(0.92, 4.2)
ax.set_ylim(1.205, 1.27)
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(["1", "2", "3"])
ax.tick_params(axis="x", which="minor", labelbottom=False)
ax.set_xlabel(r"$C_C$")
ax.set_ylabel(r"$P_{\mathrm{fail}}$ (%)")
ax.tick_params(direction="in", width=0.8, length=3.0)
ax.grid(True, linestyle=":", linewidth=0.55, color="0.78")
# legend: scheme = line style only; one open circle stands for every simulated point
for linestyle, label in (("-", "CALM (reactive)"), ("--", "CALM (proactive)"), ("-.", "38.840 (cell-edge)")):
    ax.plot([], [], linestyle=linestyle, color="black", linewidth=0.65, label=label)
ax.plot([], [], linestyle="None", marker="o", markersize=3, markeredgewidth=0.6, markerfacecolor="white",
        markeredgecolor="black", color="black", label="Simulation")
ax.legend(loc="lower left", frameon=True, fontsize=6, ncol=1, handlelength=2.4, handletextpad=0.5)
fig.tight_layout(pad=0.2)
os.makedirs("results", exist_ok=True)
for path in ("results/efficiency_pareto_frontier", "efficiency_pareto_frontier"):   # results/ and where the .tex expects it
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", bbox_inches="tight")

print("frontier points (cost, fail%):")
for name in ("RRM-only", "38.840 relax.", "CALM (reactive)", "CALM (proactive)", "A3-CHO", "PCHO", "Predictor-only"):
    print(f"  {name:18s}", " ".join(f"({c:.2f},{f:.3f})" for c, f in points[name]))
