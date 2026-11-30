import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from calm import Algorithm1, Config

n_seeds = 50
t_value = stats.t.ppf(
    0.975, n_seeds - 1
)  # get the t quantile so that the 95% CI is mean +- t_value * std / sqrt(n_seeds)

# per-event relative energy weights of each setting, keyed by its x axis label
weighting_dict = {
    "TR 38.840": {"e_meas": 1.0, "e_report": 2.0, "e_scan": 1.5, "e_probe": 3.0, "e_cho": 2.5, "e_rrc": 2.0},
    "meas-\ndominant": {"e_meas": 2.0, "e_report": 2.5, "e_scan": 2.0, "e_probe": 3.0, "e_cho": 2.0, "e_rrc": 1.5},
    "signaling-\nheavy": {"e_meas": 1.0, "e_report": 1.0, "e_scan": 3.0, "e_probe": 6.0, "e_cho": 6.0, "e_rrc": 4.0},
}

bars_dict = {}
for policy in ["a3_cho", "calm", "calm_lookahead"]:
    bars_dict[policy] = []
    for weights in weighting_dict.values():  # e.g., {"e_meas": 1.0, "e_report": 2.0, ...}
        cost_per_seed = []
        for seed in range(n_seeds):
            cfg = Config(seed=seed, scenario_type="rma", area_m=7000.0, ue_speed_ms=35.0, n_ue=80, **weights)
            kpi_dict = Algorithm1(cfg, policy).run()
            cost_per_seed.append(kpi_dict["ue_ctrl_cost_per_ueslot"])

        cost = np.mean(cost_per_seed)
        cost_ci = t_value * np.std(cost_per_seed, ddof=1) / np.sqrt(n_seeds)
        bars_dict[policy].append((cost, cost_ci))

plt.rcParams.update(
    {"font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.8, "figure.dpi": 600}
)
fig, ax = plt.subplots(figsize=(3.45, 2.5))
x = np.arange(len(weighting_dict))
bar_width = 0.26
cost, cost_ci = np.array(bars_dict["a3_cho"]).T
ax.bar(
    x - bar_width,
    cost,
    bar_width,
    yerr=cost_ci,
    capsize=2,
    edgecolor="black",
    linewidth=0.6,
    error_kw={"elinewidth": 0.6},
    label="A3-CHO",
    facecolor="white",
    hatch="////",
)
cost, cost_ci = np.array(bars_dict["calm"]).T
ax.bar(
    x,
    cost,
    bar_width,
    yerr=cost_ci,
    capsize=2,
    edgecolor="black",
    linewidth=0.6,
    error_kw={"elinewidth": 0.6},
    label="CALM reactive",
    facecolor="0.45",
)
cost, cost_ci = np.array(bars_dict["calm_lookahead"]).T
ax.bar(
    x + bar_width,
    cost,
    bar_width,
    yerr=cost_ci,
    capsize=2,
    edgecolor="black",
    linewidth=0.6,
    error_kw={"elinewidth": 0.6},
    label="CALM proactive",
    facecolor="0.78",
)
ax.set_xticks(x, list(weighting_dict.keys()), fontsize=6.0)
ax.set_ylabel(r"$C_C$")
ax.tick_params(direction="in", width=0.8, length=3.0)
ax.grid(True, linestyle=":", linewidth=0.55, color="0.78")
ax.legend(loc="upper left", fontsize=6.0)
os.makedirs("results", exist_ok=True)
fig.savefig("results/efficiency_weight_sensitivity.pdf", bbox_inches="tight")
fig.savefig("results/efficiency_weight_sensitivity.png", bbox_inches="tight")
