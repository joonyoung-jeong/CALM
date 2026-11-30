import numpy as np

from .scenario import Scenario, TIER_TN, sigmoid
from .slow_layer import solve_slow_rrm, network_utility
from .fast_layer import (
    POLICIES,
    init_mobility_ctrl_state,
    compute_ue_ctrl_cost,
    apply_decision,
)


def inverse_logistic(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# truth_dict: dict of per-UE arrays from Scenario.ground_truth(), Eq. (15)-(17)
# meas_suppressed: per-UE bool from the mobility_ctrl_state_dict, set by apply_decision() in fast_layer.py
# cfg: Config object
# ran_gen: the shared numpy Generator
def estimate_risk(truth_dict, meas_suppressed, cfg, ran_gen):  # Eq. (14)
    n_ue = len(meas_suppressed)
    noise_std = cfg.predictor_noise + cfg.suppress_noise_penalty * meas_suppressed
    p_R = sigmoid(
        inverse_logistic(truth_dict["p_R"])
        + ran_gen.normal(0.0, 1.0, size=n_ue) * noise_std
    )
    p_H = sigmoid(
        inverse_logistic(truth_dict["p_H"])
        + ran_gen.normal(0.0, 1.0, size=n_ue) * noise_std
    )
    tn_dwell_time = truth_dict["tn_dwell_time"] * np.exp(
        ran_gen.normal(0.0, 0.3 * (1 + meas_suppressed), size=n_ue)
    )
    is_flip_fallback = ran_gen.random(n_ue) < (
        0.05 + 0.15 * noise_std / (1 + noise_std)
    )
    short_horizon_risk_indicators_dict = {
        "p_R": p_R,
        "p_H": p_H,
        "tn_dwell_time": tn_dwell_time,
        "fallback_necessity_score": np.where(
            is_flip_fallback,
            1 - truth_dict["fallback_necessity_score"],
            truth_dict["fallback_necessity_score"],
        ),
        "serving_rsrp_dbm": truth_dict["serving_rsrp_dbm"],
        "a3_neigh_margin": truth_dict["a3_neigh_margin"],
    }
    return short_horizon_risk_indicators_dict


# KPI: key performance indicator
KPI_SET = (
    "ue_slots",
    "ue_ctrl_cost",
    "meas_report_cost",
    "scan_probe_cost",
    "cho_rrc_cost",
    "rlf_cnt",
    "hof_cnt",
    "interruption_cost",
    "ntn_use_penalty",
    "delay_sum",
    "delay_viol_cnt",
    "ue_on_ntn_cnt",
    "cho_cnt",
    "probe_cnt",
    "report_cnt",
    "u_net",
    "tn_energy",
)


# cfg: Config object
# policy: policy name, a key of the POLICIES dict in fast_layer.py (e.g. "calm", "a3_cho")
class Algorithm1:
    def __init__(self, cfg, policy):
        self.cfg = cfg
        self.policy = POLICIES[policy]
        self.ran_gen = np.random.default_rng(cfg.seed)
        self.scenario = Scenario(cfg, self.ran_gen)

    # This routine runs a scenario and returns the KPIs per UE-slot
    def run(self):
        cfg = self.cfg
        ran_gen = self.ran_gen
        scenario = self.scenario
        mobility_ctrl_state_dict = init_mobility_ctrl_state(cfg.n_ue)
        tier_per_node = scenario.tier_per_node
        kpi_sums_dict = dict.fromkeys(KPI_SET, 0)
        for _ in range(cfg.n_slow_slots):
            scenario.step()  # advance the scenario by one slot (dt_s)
            sinr_db_ue_by_node = scenario.compute_sinr_db()  # Eq. (7)
            association_per_ue, bandwidth_split_per_tier, tx_power_in_w_per_node = (
                solve_slow_rrm(
                    sinr_db_ue_by_node,
                    scenario.last_rx_dbm_ue_by_node,
                    cfg,
                    tier_per_node,
                )
            )  # Eq. (27)
            per_slot_network_utility, tn_energy_w = network_utility(
                sinr_db_ue_by_node,
                association_per_ue,
                bandwidth_split_per_tier,
                tx_power_in_w_per_node,
                cfg,
                tier_per_node,
            )  # Eq. (25) with Eq. (8), (10)
            kpi_sums_dict["u_net"] += per_slot_network_utility
            kpi_sums_dict["tn_energy"] += tn_energy_w
            is_serving_ntn = tier_per_node[association_per_ue] != TIER_TN
            for _ in range(cfg.n_fast_slots_per_slow_slot):
                scenario.step()  # advance the scenario by one slot (dt_s)
                scenario.compute_sinr_db()  # recompute and store the SINR for ground_truth()
                truth_dict = scenario.ground_truth()  # Eq. (15)-(17)
                short_horizon_risk_indicators_dict = estimate_risk(
                    truth_dict,
                    mobility_ctrl_state_dict["meas_suppressed"],
                    cfg,
                    ran_gen,
                )
                mobility_ctrl_action_decision_dict = self.policy(
                    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
                )
                slot_result_dict = apply_decision(
                    mobility_ctrl_action_decision_dict,
                    truth_dict,
                    mobility_ctrl_state_dict,
                    cfg,
                    ran_gen,
                    is_serving_ntn,
                )
                ue_ctrl_cost_components_dict = compute_ue_ctrl_cost(
                    mobility_ctrl_action_decision_dict, cfg
                )  # Eq. (20)
                kpi_sums_dict["ue_slots"] += cfg.n_ue
                kpi_sums_dict["meas_report_cost"] += float(
                    np.sum(ue_ctrl_cost_components_dict["meas_report"])
                )
                kpi_sums_dict["scan_probe_cost"] += float(
                    np.sum(ue_ctrl_cost_components_dict["scan_probe"])
                )
                kpi_sums_dict["cho_rrc_cost"] += float(
                    np.sum(ue_ctrl_cost_components_dict["cho_rrc"])
                )
                kpi_sums_dict["ue_ctrl_cost"] += float(
                    np.sum(
                        ue_ctrl_cost_components_dict["meas_report"]
                        + ue_ctrl_cost_components_dict["scan_probe"]
                        + ue_ctrl_cost_components_dict["cho_rrc"]
                    )
                )
                for key in (
                    "rlf_cnt",
                    "hof_cnt",
                    "interruption_cost",
                    "ntn_use_penalty",
                    "delay_sum",
                    "delay_viol_cnt",
                    "ue_on_ntn_cnt",
                ):
                    kpi_sums_dict[key] += slot_result_dict[key]
                kpi_sums_dict["cho_cnt"] += int(
                    np.sum(mobility_ctrl_action_decision_dict["do_cho"])
                )
                kpi_sums_dict["probe_cnt"] += int(
                    np.sum(mobility_ctrl_action_decision_dict["do_probe"])
                )
                kpi_sums_dict["report_cnt"] += float(
                    np.sum(mobility_ctrl_action_decision_dict["meas_level"] * 0.8)
                )
        ue_slots = kpi_sums_dict["ue_slots"]
        return {
            "rlf_prob": kpi_sums_dict["rlf_cnt"] / ue_slots,
            "hof_prob": kpi_sums_dict["hof_cnt"] / ue_slots,
            "fail_prob": (kpi_sums_dict["rlf_cnt"] + kpi_sums_dict["hof_cnt"])
            / ue_slots,
            "ue_ctrl_cost_per_ueslot": kpi_sums_dict["ue_ctrl_cost"] / ue_slots,
            "meas_report_cost_per_ueslot": kpi_sums_dict["meas_report_cost"] / ue_slots,
            "scan_probe_cost_per_ueslot": kpi_sums_dict["scan_probe_cost"] / ue_slots,
            "cho_rrc_cost_per_ueslot": kpi_sums_dict["cho_rrc_cost"] / ue_slots,
            "interruption_cost_per_ueslot": kpi_sums_dict["interruption_cost"]
            / ue_slots,  # Eq. (23)
            "ntn_use_penalty_per_ueslot": kpi_sums_dict["ntn_use_penalty"]
            / ue_slots,  # Eq. (22)
            "mean_delay_ms": kpi_sums_dict["delay_sum"] / ue_slots,
            "delay_violation_ratio": kpi_sums_dict["delay_viol_cnt"] / ue_slots,
            "ntn_residence_ratio": kpi_sums_dict["ue_on_ntn_cnt"] / ue_slots,
            "cho_per_ueslot": kpi_sums_dict["cho_cnt"] / ue_slots,
            "probe_per_ueslot": kpi_sums_dict["probe_cnt"] / ue_slots,
            "report_per_ueslot": kpi_sums_dict["report_cnt"] / ue_slots,
            "u_net": kpi_sums_dict["u_net"] / cfg.n_slow_slots,
            "tn_energy": kpi_sums_dict["tn_energy"] / cfg.n_slow_slots,
        }  # Eq. (25), (10)
