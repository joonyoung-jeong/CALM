import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from calm import Algorithm1, Config

n_seeds = 50
t_value = stats.t.ppf(
    0.975, n_seeds - 1
)  # get the t quantile so that the 95% CI is mean +- t_value * std / sqrt(n_seeds)

# x axis labels
scheme_dict = {
    "blaster_only": "RRM-\nonly",
    "always_measure": "Always-\nmeas.",
    "cho_all": "CHO-\nall",
    "a3_cho": "A3-\nCHO",
    "predictor_only": "Pred.-\nonly",
    "calm": "CALM\nreactive",
    "calm_lookahead": "CALM\nproactive",
}

bars_dict = {}
bars_dict["UMa"] = []
for policy in scheme_dict:  # e.g., "a3_cho"
    cost_per_seed = []
    fail_prob_per_seed = []
    for seed in range(n_seeds):
        cfg = Config(seed=seed, scenario_type="uma")
        kpi_dict = Algorithm1(cfg, policy).run()
        cost_per_seed.append(kpi_dict["ue_ctrl_cost_per_ueslot"])
        fail_prob_per_seed.append(kpi_dict["fail_prob"])

    cost = np.mean(cost_per_seed)
    cost_ci = t_value * np.std(cost_per_seed, ddof=1) / np.sqrt(n_seeds)
    p_fail_percentage = 100 * np.mean(fail_prob_per_seed)
    p_fail_percentage_ci = 100 * (t_value * np.std(fail_prob_per_seed, ddof=1) / np.sqrt(n_seeds))
    bars_dict["UMa"].append((cost, cost_ci, p_fail_percentage, p_fail_percentage_ci))

bars_dict["RMa"] = []
for policy in scheme_dict:
    cost_per_seed = []
    fail_prob_per_seed = []
    for seed in range(n_seeds):
        cfg = Config(seed=seed, scenario_type="rma", area_m=7000.0, ue_speed_ms=35.0, n_ue=80)
        kpi_dict = Algorithm1(cfg, policy).run()
        cost_per_seed.append(kpi_dict["ue_ctrl_cost_per_ueslot"])
        fail_prob_per_seed.append(kpi_dict["fail_prob"])

    cost = np.mean(cost_per_seed)
    cost_ci = t_value * np.std(cost_per_seed, ddof=1) / np.sqrt(n_seeds)
    p_fail_percentage = 100 * np.mean(fail_prob_per_seed)
    p_fail_percentage_ci = 100 * (t_value * np.std(fail_prob_per_seed, ddof=1) / np.sqrt(n_seeds))
    bars_dict["RMa"].append((cost, cost_ci, p_fail_percentage, p_fail_percentage_ci))

plt.rcParams.update(
    {"font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.8, "figure.dpi": 600}
)
fig, (ax_fail, ax_cost) = plt.subplots(2, 1, figsize=(3.45, 3.6), sharex=True)
x = np.arange(len(scheme_dict))
bar_width = 0.38
cost, cost_ci, p_fail_percentage, p_fail_percentage_ci = np.array(bars_dict["UMa"]).T
ax_fail.bar(
    x - 0.5 * bar_width,
    p_fail_percentage,
    bar_width,
    yerr=p_fail_percentage_ci,
    capsize=1.5,
    error_kw={"elinewidth": 0.5},
    edgecolor="black",
    linewidth=0.6,
    color="white",
    label="UMa",
)
ax_cost.bar(
    x - 0.5 * bar_width,
    cost,
    bar_width,
    yerr=cost_ci,
    capsize=1.5,
    error_kw={"elinewidth": 0.5},
    edgecolor="black",
    linewidth=0.6,
    color="white",
    label="UMa",
)
cost, cost_ci, p_fail_percentage, p_fail_percentage_ci = np.array(bars_dict["RMa"]).T
ax_fail.bar(
    x + 0.5 * bar_width,
    p_fail_percentage,
    bar_width,
    yerr=p_fail_percentage_ci,
    capsize=1.5,
    error_kw={"elinewidth": 0.5},
    edgecolor="black",
    linewidth=0.6,
    color="0.55",
    label="RMa",
)
ax_cost.bar(
    x + 0.5 * bar_width,
    cost,
    bar_width,
    yerr=cost_ci,
    capsize=1.5,
    error_kw={"elinewidth": 0.5},
    edgecolor="black",
    linewidth=0.6,
    color="0.55",
    label="RMa",
)
ax_fail.set_ylabel(r"$P_{\mathrm{fail}}$ (%)")
ax_fail.legend(loc="upper right", fontsize=6.5, ncol=2)
ax_fail.tick_params(direction="in", width=0.8, length=3.0)
ax_fail.grid(True, linestyle=":", linewidth=0.55, color="0.78")
ax_cost.set_ylabel(r"$C_C$")
ax_cost.set_xticks(x, list(scheme_dict.values()), fontsize=6.0)
ax_cost.tick_params(direction="in", width=0.8, length=3.0)
ax_cost.grid(True, linestyle=":", linewidth=0.55, color="0.78")
ax_cost.get_xticklabels()[5].set_fontweight("bold")  # CALM reactive
ax_cost.get_xticklabels()[6].set_fontweight("bold")  # CALM proactive
os.makedirs("results", exist_ok=True)
fig.savefig("results/efficiency_bars.pdf", bbox_inches="tight")
fig.savefig("results/efficiency_bars.png", bbox_inches="tight")
