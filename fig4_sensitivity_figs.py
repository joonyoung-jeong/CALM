"""UE control cost under several per-event energy weightings (realistic RMa):
the TR 38.840-anchored default plus measurement-dominant and signaling-heavy settings."""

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
RMA = dict(scenario_type="rma", area_m=7000.0, ue_speed_ms=35.0, n_ue=80)
WEIGHTINGS = {   # per-event relative energy weights for each setting
    "TR 38.840": dict(e_meas=1.0, e_report=2.0, e_scan=1.5, e_probe=3.0, e_cho=2.5, e_rrc=2.0),
    "meas-\ndominant": dict(e_meas=2.0, e_report=2.5, e_scan=2.0, e_probe=3.0, e_cho=2.0, e_rrc=1.5),
    "signaling-\nheavy": dict(e_meas=1.0, e_report=1.0, e_scan=3.0, e_probe=6.0, e_cho=6.0, e_rrc=4.0),
}
POLICIES = [("a3_cho", "A3-CHO", dict(facecolor="white", hatch="////")),
            ("calm", "CALM reactive", dict(facecolor="0.45")),
            ("calm_lookahead", "CALM proactive", dict(facecolor="0.78"))]

results = {policy: [run(policy, N_SEEDS, **weights, **RMA) for weights in WEIGHTINGS.values()]
           for policy, _, _ in POLICIES}

x = np.arange(len(WEIGHTINGS))
bar_width = 0.26
fig, ax = plt.subplots(figsize=(3.45, 2.5))
for i, (policy, label, bar_style) in enumerate(POLICIES):
    ax.bar(x + (i - 1) * bar_width, [r["ue_ctrl_cost_per_ueslot"] for r in results[policy]], bar_width,
           yerr=[r["ue_ctrl_cost_per_ueslot_ci"] for r in results[policy]], capsize=2, edgecolor="black",
           linewidth=0.6, error_kw=dict(elinewidth=0.6), label=label, **bar_style)
ax.set_xticks(x)
ax.set_xticklabels(list(WEIGHTINGS), fontsize=6.0)
ax.set_ylabel(r"$C_C$")
ax.tick_params(direction="in", width=0.8, length=3.0)
ax.grid(True, linestyle=":", linewidth=0.55, color="0.78")
ax.legend(loc="upper left", frameon=True, fontsize=6.0)
fig.tight_layout(pad=0.2)
os.makedirs("results", exist_ok=True)
for path in ("results/efficiency_weight_sensitivity", "efficiency_weight_sensitivity"):   # results/ and where the .tex expects it
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", bbox_inches="tight")

print("=== RMa cost / fail% by weight setting ===")
print(f"{'setting':<18}" + "".join(f"{label[:13]:>15}" for _, label, _ in POLICIES))
for i, name in enumerate(WEIGHTINGS):
    row = "".join(f"{results[p][i]['ue_ctrl_cost_per_ueslot']:6.2f}/{100*results[p][i]['fail_prob']:4.2f}    "
                  for p, _, _ in POLICIES)
    print(f"{name.replace(chr(10), ' '):<18}{row}")
