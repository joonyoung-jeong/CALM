import os

import matplotlib.pyplot as plt
import numpy as np

from calm import Algorithm1, Config

n_seeds = 50

# (policy, Config overrides) of every point, per series
series_dict = {
    "CALM (reactive)": [
        ("calm", {"rho_C": 0.1}),
        ("calm", {"rho_C": 0.5}),
        ("calm", {"rho_C": 1.0}),
        ("calm", {"rho_C": 2.0}),
        ("calm", {"rho_C": 4.0}),
    ],
    "CALM (proactive)": [
        ("calm_lookahead", {"rho_C": 0.1}),
        ("calm_lookahead", {"rho_C": 0.5}),
        ("calm_lookahead", {"rho_C": 1.0}),
        ("calm_lookahead", {"rho_C": 2.0}),
        ("calm_lookahead", {"rho_C": 4.0}),
    ],
    "38.840 (cell-edge)": [
        (
            "a3_cho_38840",
            {"s_search_thresh_p_db": 0.0, "relax_use_low_mobility": False},
        ),  # the most aggressive value TS 38.331 allows (0..31 x 2 dB)
        ("a3_cho_38840", {"s_search_thresh_p_db": 2.0, "relax_use_low_mobility": False}),
        ("a3_cho_38840", {"s_search_thresh_p_db": 4.0, "relax_use_low_mobility": False}),
        ("a3_cho_38840", {"s_search_thresh_p_db": 8.0, "relax_use_low_mobility": False}),
        ("a3_cho_38840", {"s_search_thresh_p_db": 12.0, "relax_use_low_mobility": False}),
        ("a3_cho_38840", {"s_search_thresh_p_db": 16.0, "relax_use_low_mobility": False}),
    ],
    "A3-CHO": [("a3_cho", {})],
    "PCHO": [("pcho", {})],
}

points_dict = {}
for baseline, configs in series_dict.items():  # configs : a list
    points_dict[baseline] = []
    for policy, overrides in configs:  # e.g., ("calm", {"rho_C": 0.1})
        cost_per_seed = []
        fail_prob_per_seed = []
        for seed in range(n_seeds):
            cfg = Config(seed=seed, scenario_type="uma", **overrides)  # e.g., "rho_C": 0.1
            kpi_dict = Algorithm1(cfg, policy).run()
            cost_per_seed.append(kpi_dict["ue_ctrl_cost_per_ueslot"])
            fail_prob_per_seed.append(kpi_dict["fail_prob"])

        cost = np.mean(cost_per_seed)
        p_fail_percentage = 100 * np.mean(fail_prob_per_seed)
        points_dict[baseline].append((cost, p_fail_percentage))

plt.rcParams.update(
    {"font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.8, "figure.dpi": 600}
)
fig, ax = plt.subplots(figsize=(3.45, 2.6))
cost, p_fail_percentage = np.array(sorted(points_dict["CALM (reactive)"])).T
ax.plot(
    cost,
    p_fail_percentage,
    linestyle="-",
    color="black",
    linewidth=0.65,
    label="CALM (reactive)",
    marker="o",
    markersize=3,
    markerfacecolor="white",
    markeredgecolor="black",
    markeredgewidth=0.6,
)
cost, p_fail_percentage = np.array(sorted(points_dict["CALM (proactive)"])).T
ax.plot(
    cost,
    p_fail_percentage,
    linestyle="--",
    color="black",
    linewidth=0.65,
    label="CALM (proactive)",
    marker="o",
    markersize=3,
    markerfacecolor="white",
    markeredgecolor="black",
    markeredgewidth=0.6,
)
cost, p_fail_percentage = np.array(sorted(points_dict["38.840 (cell-edge)"])).T
ax.plot(
    cost,
    p_fail_percentage,
    linestyle="-.",
    color="black",
    linewidth=0.65,
    label="38.840 (cell-edge)",
    marker="o",
    markersize=3,
    markerfacecolor="white",
    markeredgecolor="black",
    markeredgewidth=0.6,
)
cost, p_fail_percentage = points_dict["A3-CHO"][0]
ax.plot(
    cost,
    p_fail_percentage,
    linestyle="None",
    marker="o",
    markersize=3,
    markerfacecolor="white",
    markeredgecolor="black",
    markeredgewidth=0.6,
)
ax.annotate("A3-CHO", (cost, p_fail_percentage), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=6)
cost, p_fail_percentage = points_dict["PCHO"][0]
ax.plot(
    cost,
    p_fail_percentage,
    linestyle="None",
    marker="o",
    markersize=3,
    markerfacecolor="white",
    markeredgecolor="black",
    markeredgewidth=0.6,
)
ax.annotate("PCHO", (cost, p_fail_percentage), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=6)
ax.set_xscale("log")
ax.set_xticks([1, 2, 3], ["1", "2", "3"])
ax.tick_params(axis="x", which="minor", labelbottom=False)
ax.tick_params(direction="in", width=0.8, length=3.0)
ax.grid(True, linestyle=":", linewidth=0.55, color="0.78")
ax.set_xlabel(r"$C_C$")
ax.set_ylabel(r"$P_{\mathrm{fail}}$ (%)")
ax.legend(loc="lower left", fontsize=6)
os.makedirs("results", exist_ok=True)
fig.savefig("results/efficiency_pareto_frontier.pdf", bbox_inches="tight")
fig.savefig("results/efficiency_pareto_frontier.png", bbox_inches="tight")
