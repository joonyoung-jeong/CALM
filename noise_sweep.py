"""Sweep the risk-estimate noise (predictor_noise, logit-domain std) from
oracle to heavily corrupted and report the CALM operating point at each level."""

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
NOISE_LEVELS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
DEFAULT_NOISE = 0.5  # value behind the paper operating points

print(f"Estimation-noise robustness (UMa, {N_SEEDS} seeds, rho_C=1, 95% CI)\n")
for policy, label in (("calm", "CALM reactive"), ("calm_lookahead", "CALM proactive")):
    print(f"== {label} ==")
    print(f"{'noise':>6} | {'C_C':>14} | {'RLF+HOF (%)':>16}")
    results = {
        noise: run(policy, N_SEEDS, scenario_type="uma", rho_C=1.0, predictor_noise=noise) for noise in NOISE_LEVELS
    }
    for noise, r in results.items():
        mark = "  <- default" if noise == DEFAULT_NOISE else ""
        print(
            f"{noise:6.2f} | {r['ue_ctrl_cost_per_ueslot']:6.3f} +/- {r['ue_ctrl_cost_per_ueslot_ci']:5.3f} | "
            f"{100 * r['fail_prob']:6.3f} +/- {100 * r['fail_prob_ci']:5.3f}{mark}"
        )
    costs = [r["ue_ctrl_cost_per_ueslot"] for r in results.values()]
    fail_pcts = [100 * r["fail_prob"] for r in results.values()]
    base_cost = results[DEFAULT_NOISE]["ue_ctrl_cost_per_ueslot"]
    base_fail_pct = 100 * results[DEFAULT_NOISE]["fail_prob"]
    max_cost_dev = max(abs(c - base_cost) for c in costs)
    print(
        f"  span over noise 0..2.0:  C_C {min(costs):.3f}-{max(costs):.3f} "
        f"(max dev from default {max_cost_dev:.3f}, {100 * max_cost_dev / base_cost:.1f}%);  "
        f"RLF+HOF {min(fail_pcts):.3f}-{max(fail_pcts):.3f}% (max dev {max(abs(f - base_fail_pct) for f in fail_pcts):.3f} pp)\n"
    )
