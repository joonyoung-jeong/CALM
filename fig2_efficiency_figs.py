"""Per-scheme operating points (Table II) and the grouped bar figure
(efficiency_bars): reliability and UE control cost, UMa and RMa, 50 seeds.

Two stacked panels sharing the x-axis (reliability on top, UE control cost
below), with the benign UMa and stressed RMa scenarios as a grouped bar pair per
scheme: reliability saturates once handovers execute, so per-scheme bars make
"same reliability, very different cost" immediate, and the UMa/RMa pairing shows
that the cost gap is scenario-independent while the failure level is not."""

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
SCENARIOS = [("UMa", dict(scenario_type="uma"), "white"),
             ("RMa", dict(scenario_type="rma", area_m=7000.0, ue_speed_ms=35.0, n_ue=80), "0.55")]
SCHEMES = [("blaster_only", "RRM-\nonly"), ("always_measure", "Always-\nmeas."),
           ("cho_all", "CHO-\nall"), ("a3_cho", "A3-\nCHO"), ("predictor_only", "Pred.-\nonly"),
           ("calm", "CALM\nreactive"), ("calm_lookahead", "CALM\nproactive")]
CALM_POLICIES = ("calm", "calm_lookahead")

print("Bars UMa + RMa ...")
results = {name: {policy: run(policy, N_SEEDS, **(dict(rho_C=1.0) if policy in CALM_POLICIES else {}), **scenario)
                  for policy, _ in SCHEMES} for name, scenario, _ in SCENARIOS}

x = np.arange(len(SCHEMES))
bar_width = 0.38
fig, (ax_fail, ax_cost) = plt.subplots(2, 1, figsize=(3.45, 3.6), sharex=True)
for i, (name, _, face_color) in enumerate(SCENARIOS):
    r = results[name]
    bar_style = dict(capsize=1.5, error_kw=dict(elinewidth=0.5), edgecolor="black",
                     linewidth=0.6, color=face_color, label=name)
    ax_fail.bar(x + (i - 0.5) * bar_width, [100 * r[p]["fail_prob"] for p, _ in SCHEMES], bar_width,
                yerr=[100 * r[p]["fail_prob_ci"] for p, _ in SCHEMES], **bar_style)
    ax_cost.bar(x + (i - 0.5) * bar_width, [r[p]["ue_ctrl_cost_per_ueslot"] for p, _ in SCHEMES], bar_width,
                yerr=[r[p]["ue_ctrl_cost_per_ueslot_ci"] for p, _ in SCHEMES], **bar_style)
ax_fail.set_ylabel(r"$P_{\mathrm{fail}}$ (%)")
ax_fail.legend(loc="upper right", frameon=True, fontsize=6.5, ncol=2)
ax_cost.set_ylabel(r"$C_C$")
ax_cost.set_xticks(x)
ax_cost.set_xticklabels([label for _, label in SCHEMES], fontsize=6.0)
for ax in (ax_fail, ax_cost):
    ax.tick_params(direction="in", width=0.8, length=3.0)
    ax.grid(True, linestyle=":", linewidth=0.55, color="0.78")
for tick_label, (policy, _) in zip(ax_cost.get_xticklabels(), SCHEMES):   # keep "ours" salient
    if policy in CALM_POLICIES:
        tick_label.set_fontweight("bold")
fig.tight_layout(pad=0.2)
os.makedirs("results", exist_ok=True)
for path in ("results/efficiency_bars", "efficiency_bars"):   # results/ and where the .tex expects it
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", bbox_inches="tight")

for name, r in results.items():
    print(f"  efficiency_bars [{name}]: " + ", ".join(
        f"{label.replace(chr(10), ' ')}={r[p]['ue_ctrl_cost_per_ueslot']:.2f}/{100*r[p]['fail_prob']:.2f}%"
        for p, label in SCHEMES))
