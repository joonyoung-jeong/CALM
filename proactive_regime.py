"""Fast-degradation stress sweep: push speed and cell density until the SINR
can fall faster than the prepare-to-complete pipeline, and check whether the
proactive variant's reliability CI ever separates from the reactive one."""

import numpy as np
from scipy import stats

from calm import Algorithm1, Config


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
REGIMES = [
    ("UMa baseline   v25 ISD~500", {"ue_speed_ms": 25.0, "area_m": 2000.0}),
    ("fast/dense     v40 ISD~250", {"ue_speed_ms": 40.0, "area_m": 1000.0}),
    ("very fast/micro v60 ISD~150", {"ue_speed_ms": 60.0, "area_m": 600.0}),
    ("extreme        v80 ISD~100", {"ue_speed_ms": 80.0, "area_m": 400.0}),
]

print(f"{'regime':30s} | {'reactive fail%':>16s} | {'proactive fail%':>16s} | {'gap pp':>7s} | CIsep")
print("-" * 100)
for label, overrides in REGIMES:
    reactive = run("calm", N_SEEDS, scenario_type="uma", rho_C=1.0, **overrides)
    proactive = run("calm_lookahead", N_SEEDS, scenario_type="uma", rho_C=1.0, **overrides)
    reactive_fail_pct, reactive_ci_pct = 100 * reactive["fail_prob"], 100 * reactive["fail_prob_ci"]
    proactive_fail_pct, proactive_ci_pct = 100 * proactive["fail_prob"], 100 * proactive["fail_prob_ci"]
    gap_pp = 100 * (reactive["fail_prob"] - proactive["fail_prob"])
    ci_separated = (reactive_fail_pct - reactive_ci_pct) > (proactive_fail_pct + proactive_ci_pct) and gap_pp >= 0.10
    print(
        f"{label:30s} | {reactive_fail_pct:7.3f} +/-{reactive_ci_pct:5.3f} | {proactive_fail_pct:7.3f} +/-{proactive_ci_pct:5.3f} | "
        f"{gap_pp:+7.3f} | {'YES' if ci_separated else 'no'}  (react cost {reactive['ue_ctrl_cost_per_ueslot']:.2f} "
        f"proact {proactive['ue_ctrl_cost_per_ueslot']:.2f})"
    )
