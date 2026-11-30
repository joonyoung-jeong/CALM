import numpy as np

from .scenario import A3_OFFSET_DB, A3_HYS_DB, sigmoid


# below are utility functions
def init_mobility_ctrl_state(
    n_ue,
):  # z_i of Eq. (19) plus the memory of two baselines, all per UE
    mobility_ctrl_state_dict = {
        "prepared_cho": np.zeros(n_ue, bool),
        "prepared_ntn": np.zeros(n_ue, bool),
        "on_ntn": np.zeros(n_ue, bool),
        "meas_suppressed": np.zeros(
            n_ue, bool
        ),  # measurement suppressed in the last slot
        "cho_age_slots": np.zeros(
            n_ue, int
        ),  # slots since the CHO candidate was prepared
        "srxlev_ref_db": np.full(
            n_ue, np.nan
        ),  # TS 38.304 low-mobility reference SrxlevRef
        "lowmob_time_s": np.zeros(
            n_ue
        ),  # time within +/- s-SearchDeltaP of the reference
        "prev_a3_margin_db": np.full(n_ue, np.nan),
    }  # PCHO trend state
    return mobility_ctrl_state_dict


def empty_decision(n_ue, cfg):
    mobility_ctrl_action_decision_dict = {
        "meas_level": np.full(n_ue, cfg.meas_level_keep),
        "do_cho": np.zeros(n_ue, bool),
        "do_probe": np.zeros(n_ue, bool),
        "do_fallback": np.zeros(n_ue, bool),
        "do_return": np.zeros(n_ue, bool),
    }
    return mobility_ctrl_action_decision_dict


def compute_ue_ctrl_cost(mobility_ctrl_action_decision_dict, cfg):  # Eq. (20)
    n_handover_events = (
        mobility_ctrl_action_decision_dict["do_cho"].astype(float)
        + mobility_ctrl_action_decision_dict["do_fallback"].astype(float)
        + mobility_ctrl_action_decision_dict["do_return"].astype(float)
    )
    n_rrc_transmissions = (
        mobility_ctrl_action_decision_dict["do_cho"]
        | mobility_ctrl_action_decision_dict["do_fallback"]
        | mobility_ctrl_action_decision_dict["do_return"]
    ).astype(float)
    n_probes = mobility_ctrl_action_decision_dict["do_probe"].astype(float)
    ue_ctrl_cost_components_dict = {
        "meas_report": cfg.e_meas * mobility_ctrl_action_decision_dict["meas_level"]
        + cfg.e_report
        * (
            mobility_ctrl_action_decision_dict["meas_level"] * 0.8
        ),  # reports scale with measurement
        "scan_probe": cfg.e_scan * n_probes + cfg.e_probe * n_probes,
        "cho_rrc": cfg.e_cho * n_handover_events + cfg.e_rrc * n_rrc_transmissions,
    }
    return ue_ctrl_cost_components_dict


# below are helpers for the baseline policies
def is_risky(short_horizon_risk_indicators_dict, cfg):
    is_risky_per_ue = (short_horizon_risk_indicators_dict["p_R"] > cfg.epsilon_R) | (
        short_horizon_risk_indicators_dict["p_H"] > cfg.epsilon_H
    )
    return is_risky_per_ue


def baseline_reactive_rule(
    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
):  # baseline tier rule: fall back on any risk, return when none
    risky = is_risky(short_horizon_risk_indicators_dict, cfg)
    do_fallback = (
        mobility_ctrl_state_dict["prepared_ntn"] | mobility_ctrl_state_dict["on_ntn"]
    ) & risky
    do_return = mobility_ctrl_state_dict["on_ntn"] & ~risky
    return do_fallback, do_return


def baseline_meas_relax_rule(
    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
):  # TS 38.304 Sec. 5.2.4.9 relaxation from the serving RSRP, Srxlev = RSRP - RSRP_min
    srxlev_db = (
        short_horizon_risk_indicators_dict["serving_rsrp_dbm"] - cfg.rsrp_min_dbm
    )
    reset_reference = np.isnan(mobility_ctrl_state_dict["srxlev_ref_db"]) | (
        np.abs(srxlev_db - mobility_ctrl_state_dict["srxlev_ref_db"])
        >= cfg.s_search_delta_p_db
    )
    mobility_ctrl_state_dict["srxlev_ref_db"] = np.where(
        reset_reference, srxlev_db, mobility_ctrl_state_dict["srxlev_ref_db"]
    )
    mobility_ctrl_state_dict["lowmob_time_s"] = np.where(
        reset_reference, 0.0, mobility_ctrl_state_dict["lowmob_time_s"] + cfg.dt_s
    )
    relax = np.ones_like(srxlev_db, dtype=bool)
    if cfg.relax_use_low_mobility:
        relax &= mobility_ctrl_state_dict["lowmob_time_s"] >= cfg.t_search_delta_p_s
    if cfg.relax_use_cell_edge:
        relax &= srxlev_db > cfg.s_search_thresh_p_db
    meas_level = np.where(relax, cfg.meas_level_suppress, cfg.meas_level_keep)
    return meas_level


# below are the baseline policies
def policy_blaster_only(
    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
):  # RRM-only baseline
    mobility_ctrl_action_decision_dict = empty_decision(
        len(short_horizon_risk_indicators_dict["p_R"]), cfg
    )
    mobility_ctrl_action_decision_dict["meas_level"][:] = cfg.meas_level_suppress
    return mobility_ctrl_action_decision_dict


def policy_always_measure(
    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
):  # Always-measure baseline
    mobility_ctrl_action_decision_dict = empty_decision(
        len(short_horizon_risk_indicators_dict["p_R"]), cfg
    )
    mobility_ctrl_action_decision_dict["meas_level"][:] = cfg.meas_level_enhance
    mobility_ctrl_action_decision_dict["do_cho"][:] = True
    mobility_ctrl_action_decision_dict["do_probe"][:] = True
    (
        mobility_ctrl_action_decision_dict["do_fallback"],
        mobility_ctrl_action_decision_dict["do_return"],
    ) = baseline_reactive_rule(
        short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
    )
    return mobility_ctrl_action_decision_dict


def policy_cho_all(
    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
):  # CHO-all baseline
    mobility_ctrl_action_decision_dict = empty_decision(
        len(short_horizon_risk_indicators_dict["p_R"]), cfg
    )
    mobility_ctrl_action_decision_dict["do_cho"][:] = True
    return mobility_ctrl_action_decision_dict


def policy_a3_cho(
    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
):  # A3-CHO baseline: prepare on the A3 rising edge, reuse until released (FCHO)
    mobility_ctrl_action_decision_dict = empty_decision(
        len(short_horizon_risk_indicators_dict["p_R"]), cfg
    )
    mobility_ctrl_action_decision_dict["do_cho"] = (
        short_horizon_risk_indicators_dict["p_H"] > cfg.epsilon_H
    ) & ~mobility_ctrl_state_dict["prepared_cho"]
    return mobility_ctrl_action_decision_dict


def policy_a3_cho_38840(
    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
):  # A3-CHO with the 38.304 relaxation baseline
    mobility_ctrl_action_decision_dict = policy_a3_cho(
        short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
    )
    mobility_ctrl_action_decision_dict["meas_level"] = baseline_meas_relax_rule(
        short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
    )
    return mobility_ctrl_action_decision_dict


def policy_pcho(
    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
):  # PCHO baseline (Lee et al. 2020): prepare when the extrapolated A3 margin meets the A3 condition
    mobility_ctrl_action_decision_dict = empty_decision(
        len(short_horizon_risk_indicators_dict["p_R"]), cfg
    )
    a3_margin_db = short_horizon_risk_indicators_dict["a3_neigh_margin"]
    margin_trend_db = np.where(
        np.isnan(mobility_ctrl_state_dict["prev_a3_margin_db"]),
        0.0,
        a3_margin_db - mobility_ctrl_state_dict["prev_a3_margin_db"],
    )
    mobility_ctrl_state_dict["prev_a3_margin_db"] = a3_margin_db.copy()
    a3_threshold_db = A3_OFFSET_DB + A3_HYS_DB
    predicted_margin_db = a3_margin_db + margin_trend_db * cfg.pcho_pred_horizon
    mobility_ctrl_action_decision_dict["do_cho"] = (
        (predicted_margin_db > a3_threshold_db) | (a3_margin_db > a3_threshold_db)
    ) & ~mobility_ctrl_state_dict["prepared_cho"]
    return mobility_ctrl_action_decision_dict


def policy_predictor_only(
    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
):  # Predictor-only baseline: fixed reaction rule on the risk indicators
    mobility_ctrl_action_decision_dict = empty_decision(
        len(short_horizon_risk_indicators_dict["p_R"]), cfg
    )
    risky = is_risky(short_horizon_risk_indicators_dict, cfg)
    mobility_ctrl_action_decision_dict["meas_level"] = np.where(
        risky, cfg.meas_level_enhance, cfg.meas_level_keep
    )
    mobility_ctrl_action_decision_dict["do_cho"] = risky & (
        short_horizon_risk_indicators_dict["p_H"] > cfg.epsilon_H
    )
    mobility_ctrl_action_decision_dict["do_probe"] = risky & (
        short_horizon_risk_indicators_dict["p_R"] > cfg.epsilon_R
    )
    (
        mobility_ctrl_action_decision_dict["do_fallback"],
        mobility_ctrl_action_decision_dict["do_return"],
    ) = baseline_reactive_rule(
        short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
    )
    return mobility_ctrl_action_decision_dict


# below are helpers for the CALM policies
def tn_stability_indicator(short_horizon_risk_indicators_dict, cfg):  # Eq. (21)
    tn_stable = (
        (short_horizon_risk_indicators_dict["p_R"] <= cfg.epsilon_R)
        & (short_horizon_risk_indicators_dict["p_H"] <= cfg.epsilon_H)
        & (short_horizon_risk_indicators_dict["tn_dwell_time"] >= cfg.T_min_slots)
    ).astype(float)
    return tn_stable


def tn_first_rule(
    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
):  # Eq. (35)-(36), with the return condition on F_fb
    fallback_need = np.clip(
        short_horizon_risk_indicators_dict["fallback_necessity_score"], 0.0, 1.0
    )
    do_fallback = (
        mobility_ctrl_state_dict["prepared_ntn"] | mobility_ctrl_state_dict["on_ntn"]
    ) & (fallback_need >= cfg.epsilon_fb)
    do_return = mobility_ctrl_state_dict["on_ntn"] & (fallback_need < cfg.epsilon_fb)
    return do_fallback, do_return


def meas_level_rule(risk, tn_stable, cfg):  # Eq. (34)
    meas_level = np.where(
        risk > cfg.epsilon_H,
        cfg.meas_level_enhance,
        np.where(tn_stable > 0, cfg.meas_level_suppress, cfg.meas_level_keep),
    )
    return meas_level


# below are the CALM policies
def policy_calm(
    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
):  # CALM reactive, Eq. (31)-(36) with H = 1
    mobility_ctrl_action_decision_dict = empty_decision(
        len(short_horizon_risk_indicators_dict["p_R"]), cfg
    )
    tn_stable = tn_stability_indicator(short_horizon_risk_indicators_dict, cfg)
    fallback_need = np.clip(
        short_horizon_risk_indicators_dict["fallback_necessity_score"], 0.0, 1.0
    )
    # CHO covers HOF and the RLF that occurs while a TN cell is still available;
    # NTN probing is reserved for predicted fallback need
    benefit_cho = (
        cfg.kappa_H * short_horizon_risk_indicators_dict["p_H"]
        + cfg.kappa_R * short_horizon_risk_indicators_dict["p_R"] * (1 - fallback_need)
    ) * cfg.M_H
    benefit_probe = (
        cfg.kappa_R
        * short_horizon_risk_indicators_dict["p_R"]
        * fallback_need
        * cfg.M_N
    )
    mobility_ctrl_action_decision_dict["do_cho"] = benefit_cho > cfg.rho_C * (
        cfg.e_cho + cfg.e_rrc
    )
    mobility_ctrl_action_decision_dict["do_probe"] = benefit_probe > (
        cfg.rho_C * (cfg.e_probe + cfg.e_scan) + cfg.rho_N * tn_stable
    )
    (
        mobility_ctrl_action_decision_dict["do_fallback"],
        mobility_ctrl_action_decision_dict["do_return"],
    ) = tn_first_rule(short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg)
    mobility_ctrl_action_decision_dict["meas_level"] = meas_level_rule(
        np.maximum(
            short_horizon_risk_indicators_dict["p_R"],
            short_horizon_risk_indicators_dict["p_H"],
        ),
        tn_stable,
        cfg,
    )
    return mobility_ctrl_action_decision_dict


def policy_calm_lookahead(
    short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg
):  # CALM proactive, Eq. (28), (31)-(36)
    mobility_ctrl_action_decision_dict = empty_decision(
        len(short_horizon_risk_indicators_dict["p_R"]), cfg
    )
    tn_stable = tn_stability_indicator(short_horizon_risk_indicators_dict, cfg)
    reuse_window = max(int(cfg.horizon), 1)
    fallback_need = np.clip(
        short_horizon_risk_indicators_dict["fallback_necessity_score"], 0.0, 1.0
    )
    cho_risk = np.maximum(
        short_horizon_risk_indicators_dict["p_R"],
        sigmoid(cfg.T_min_slots - short_horizon_risk_indicators_dict["tn_dwell_time"]),
    )
    cost_cho = (cfg.e_cho + cfg.e_rrc) / reuse_window
    cost_probe = (cfg.e_probe + cfg.e_scan) / reuse_window
    benefit_cho = (
        cfg.kappa_H * short_horizon_risk_indicators_dict["p_H"]
        + cfg.kappa_R * cho_risk * (1 - fallback_need)
    ) * cfg.M_H
    benefit_probe = (
        cfg.kappa_R
        * short_horizon_risk_indicators_dict["p_R"]
        * fallback_need
        * cfg.M_N
    )
    mobility_ctrl_action_decision_dict["do_cho"] = (
        benefit_cho > cfg.rho_C * cost_cho
    ) & ~mobility_ctrl_state_dict["prepared_cho"]
    mobility_ctrl_action_decision_dict["do_probe"] = (
        benefit_probe > (cfg.rho_C * cost_probe + cfg.rho_N * tn_stable)
    ) & ~mobility_ctrl_state_dict["prepared_ntn"]
    (
        mobility_ctrl_action_decision_dict["do_fallback"],
        mobility_ctrl_action_decision_dict["do_return"],
    ) = tn_first_rule(short_horizon_risk_indicators_dict, mobility_ctrl_state_dict, cfg)
    mobility_ctrl_action_decision_dict["meas_level"] = meas_level_rule(
        np.maximum(
            short_horizon_risk_indicators_dict["p_R"],
            short_horizon_risk_indicators_dict["p_H"],
        ),
        tn_stable,
        cfg,
    )
    return mobility_ctrl_action_decision_dict


POLICIES = {
    "blaster_only": policy_blaster_only,
    "always_measure": policy_always_measure,
    "cho_all": policy_cho_all,
    "a3_cho": policy_a3_cho,
    "a3_cho_38840": policy_a3_cho_38840,
    "pcho": policy_pcho,
    "predictor_only": policy_predictor_only,
    "calm": policy_calm,
    "calm_lookahead": policy_calm_lookahead,
}


# below is the per-slot execution of a decision
def apply_decision(
    mobility_ctrl_action_decision_dict,
    truth_dict,
    mobility_ctrl_state_dict,
    cfg,
    ran_gen,
    is_serving_ntn,
):  # apply the decision to z_i, Eq. (19), then score the true RLF/HOF of this slot against the prepared candidates
    n_ue = len(truth_dict["p_R"])
    newly_prepared = (
        mobility_ctrl_action_decision_dict["do_cho"]
        & ~mobility_ctrl_state_dict["prepared_cho"]
    )
    mobility_ctrl_state_dict["prepared_cho"] = (
        mobility_ctrl_state_dict["prepared_cho"]
        | mobility_ctrl_action_decision_dict["do_cho"]
    )
    mobility_ctrl_state_dict["prepared_ntn"] = (
        mobility_ctrl_state_dict["prepared_ntn"]
        | mobility_ctrl_action_decision_dict["do_probe"]
    )
    mobility_ctrl_state_dict["cho_age_slots"] = np.where(
        ~mobility_ctrl_state_dict["prepared_cho"],
        0,
        np.where(newly_prepared, 0, mobility_ctrl_state_dict["cho_age_slots"] + 1),
    )
    mobility_ctrl_state_dict["on_ntn"] = (
        mobility_ctrl_state_dict["on_ntn"]
        | mobility_ctrl_action_decision_dict["do_fallback"]
    ) & ~mobility_ctrl_action_decision_dict["do_return"]  # sustained NTN residence

    rlf_event, hof_event = truth_dict["rlf_event"], truth_dict["hof_event"]
    has_ntn_alternative = (
        mobility_ctrl_state_dict["prepared_ntn"]
        | mobility_ctrl_state_dict["on_ntn"]
        | is_serving_ntn
    )
    tn_available = truth_dict["fallback_necessity_score"] < 0.5
    # a prepared CHO candidate executes in time with a probability that grows with its lead time
    cho_success_prob = cfg.m_cho_max * np.clip(
        mobility_ctrl_state_dict["cho_age_slots"] / cfg.cho_ready_slots, 0.0, 1.0
    )
    cho_executes = mobility_ctrl_state_dict["prepared_cho"] & (
        ran_gen.random(n_ue) < cho_success_prob
    )
    rlf_handled_by_cho = (
        rlf_event & cho_executes & tn_available
    )  # handed over within TN
    rlf_handled_by_ntn = (
        rlf_event & ~rlf_handled_by_cho & has_ntn_alternative
    )  # fell back to NTN
    rlf_unmitigated = rlf_event & ~rlf_handled_by_cho & ~has_ntn_alternative
    hof_avoided = hof_event & cho_executes
    hof_unmitigated = hof_event & ~hof_avoided
    interruption = cfg.tau_prepared_fail * np.sum(
        rlf_handled_by_cho | rlf_handled_by_ntn | hof_avoided
    ) + cfg.tau_unprepared_fail * np.sum(rlf_unmitigated | hof_unmitigated)

    on_ntn_this_slot = (
        mobility_ctrl_state_dict["on_ntn"] | is_serving_ntn | rlf_handled_by_ntn
    )
    delay_ms = np.where(on_ntn_this_slot, cfg.ntn_delay_ms, cfg.tn_delay_ms)
    truly_tn_stable = (truth_dict["p_R"] <= cfg.epsilon_R) & (
        truth_dict["fallback_necessity_score"] < 0.5
    )
    ntn_use_penalty = int(
        np.sum(
            (mobility_ctrl_action_decision_dict["do_probe"] | on_ntn_this_slot)
            & truly_tn_stable
        )
    )

    released = (truth_dict["p_R"] < cfg.epsilon_R) & (
        truth_dict["p_H"] < cfg.epsilon_H
    )  # stale candidates are released
    mobility_ctrl_state_dict["prepared_cho"] = (
        mobility_ctrl_state_dict["prepared_cho"] & ~released
    )
    mobility_ctrl_state_dict["prepared_ntn"] = (
        mobility_ctrl_state_dict["prepared_ntn"] & ~released
    )
    mobility_ctrl_state_dict["cho_age_slots"] = np.where(
        released, 0, mobility_ctrl_state_dict["cho_age_slots"]
    )
    mobility_ctrl_state_dict["meas_suppressed"] = (
        mobility_ctrl_action_decision_dict["meas_level"] <= cfg.meas_level_suppress
    )
    slot_result_dict = {
        "rlf_cnt": int(np.sum(rlf_unmitigated)),
        "hof_cnt": int(np.sum(hof_unmitigated)),
        "interruption_cost": float(interruption),
        "ntn_use_penalty": ntn_use_penalty,
        "delay_sum": float(np.sum(delay_ms)),
        "delay_viol_cnt": int(np.sum(delay_ms > cfg.d_max_ms)),
        "ue_on_ntn_cnt": int(np.sum(on_ntn_this_slot)),
    }
    return slot_result_dict
