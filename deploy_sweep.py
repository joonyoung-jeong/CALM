"""Deployment-diversity sweep behind the "saving is not tied to one deployment"
statement in Section IV: vary the cell area (inter-site distance, 5-9 km) and
the UE density (60-110 users) of the realistic rural-macro scenario at 35 m/s,
and report the reactive CALM cost saving over the realistic A3-CHO baseline at
each point. Numbers for the paper text, not a figure (paper: 15-38% saving)."""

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


N_SEEDS = 8
AREAS_M = [5000.0, 7000.0, 9000.0]  # larger area => sparser rural deployment
UE_COUNTS = [60, 80, 110]
BASE = {"scenario_type": "rma", "ue_speed_ms": 35.0}


def sweep(label, settings):
    print(f"\n== sweep over {label} ==")
    print(f"{'setting':>12}{'A3 cost':>10}{'A3 fail':>9}{'CALM cost':>11}{'CALM fail':>10}{'saving':>9}")
    savings_pct = []
    for overrides, name in settings:
        a3_cho = run("a3_cho", N_SEEDS, **overrides, **BASE)
        calm = run("calm", N_SEEDS, rho_C=1.0, **overrides, **BASE)
        a3_cost, calm_cost = a3_cho["ue_ctrl_cost_per_ueslot"], calm["ue_ctrl_cost_per_ueslot"]
        saving_pct = 100 * (1 - calm_cost / a3_cost)
        savings_pct.append(saving_pct)
        print(
            f"{name:>12}{a3_cost:10.2f}{100 * a3_cho['fail_prob']:8.2f}%{calm_cost:11.2f}{100 * calm['fail_prob']:9.2f}%{saving_pct:8.0f}%"
        )
    print(f"  saving range: {min(savings_pct):.0f}-{max(savings_pct):.0f}%")
    return savings_pct


area_savings = sweep("area_m (cell sparsity)", [({"area_m": a, "n_ue": 80}, f"area={a:.0f}") for a in AREAS_M])
density_savings = sweep("n_ue (density)", [({"area_m": 7000.0, "n_ue": n}, f"n_ue={n}") for n in UE_COUNTS])
print(f"\nOVERALL saving range: {min(area_savings + density_savings):.0f}-{max(area_savings + density_savings):.0f}%")
