import numpy as np

from .scenario import TIER_TN


# sinr_db_ue_by_mbs: UE x MBS SINR in dB from Scenario.compute_sinr_db(), Eq. (7)
# association_per_ue: MBS index of each UE, X(h) of Eq. (2)
# bandwidth_split_per_tier: [TN share, NTN share] of W, epsilon(h) of Eq. (1)
# tx_power_in_w_per_mbs: transmit power p(h) in W, 0 W for a switched-off cell
# cfg: Config object
# tier_per_mbs: TIER_TN or TIER_NTN of each MBS
def network_utility(
    sinr_db_ue_by_mbs,
    association_per_ue,
    bandwidth_split_per_tier,
    tx_power_in_w_per_mbs,
    cfg,
    tier_per_mbs,
):  # Eq. (25)
    ue_idx = np.arange(association_per_ue.shape[0])

    serving_sinr_db_per_ue = sinr_db_ue_by_mbs[ue_idx, association_per_ue]  # gamma_ij of the serving MBS, Eq. (7)
    serving_sinr_lin_per_ue = 10 ** (serving_sinr_db_per_ue / 10.0)  # dB to linear

    bandwidth_hz_per_ue = bandwidth_split_per_tier[tier_per_mbs[association_per_ue]] * cfg.bandwidth_hz  # W_j, Eq. (1)

    ue_cnt_of_own_mbs_per_ue = np.bincount(association_per_ue, minlength=tier_per_mbs.shape[0])[
        association_per_ue
    ]  # k_j of the serving MBS, Eq. (4)

    rate_bps_per_ue = (bandwidth_hz_per_ue / ue_cnt_of_own_mbs_per_ue) * np.log2(
        1 + serving_sinr_lin_per_ue
    )  # R_i, Eq. (8)-(9)

    is_tn_per_mbs = tier_per_mbs == TIER_TN
    is_on_per_mbs = tx_power_in_w_per_mbs > 0  # ||p_j||_0, Eq. (10)

    tn_energy_w = (
        np.sum(is_tn_per_mbs) * cfg.p_baseline_w  # E_TN, Eq. (10) summed over all TN cells
        + (np.sum(is_on_per_mbs[is_tn_per_mbs] * cfg.p_static_w) + np.sum(tx_power_in_w_per_mbs[is_tn_per_mbs]))
    )

    per_slot_network_utility = (
        np.sum(np.log(rate_bps_per_ue + cfg.log_rate_offset)) - cfg.lambda_T * tn_energy_w
    )  # Eq. (25)

    return per_slot_network_utility, tn_energy_w


def solve_slow_rrm(sinr_db_ue_by_mbs, rx_dbm_ue_by_mbs, cfg, tier_per_mbs):
    n_mbs = sinr_db_ue_by_mbs.shape[1]
    tx_power_in_dbm_per_mbs = np.where(tier_per_mbs == TIER_TN, cfg.tn_tx_power_per_re_dbm, cfg.sat_tx_power_per_re_dbm)
    tx_power_in_w_per_mbs = 10 ** ((tx_power_in_dbm_per_mbs - 30) / 10.0)  # dBm to W
    bandwidth_split_per_tier = np.array([0.7, 0.3])  # TN share, NTN share starting point

    # TN-first association among cells above the RSRP floor
    is_above_floor_ue_by_mbs = rx_dbm_ue_by_mbs >= cfg.rsrp_min_dbm
    tn_mbs_idx = np.where(tier_per_mbs == TIER_TN)[0]
    tn_sinr_db_ue_by_mbs = np.full_like(sinr_db_ue_by_mbs, -1e9)

    tn_sinr_db_ue_by_mbs[:, tn_mbs_idx] = np.where(
        is_above_floor_ue_by_mbs[:, tn_mbs_idx],
        sinr_db_ue_by_mbs[:, tn_mbs_idx],
        -1e9,
    )

    association_per_ue = np.where(
        is_above_floor_ue_by_mbs[:, tn_mbs_idx].any(axis=1),
        tn_sinr_db_ue_by_mbs.argmax(axis=1),
        np.where(is_above_floor_ue_by_mbs, sinr_db_ue_by_mbs, -1e9).argmax(axis=1),
    )

    best_utility = network_utility(
        sinr_db_ue_by_mbs,
        association_per_ue,
        bandwidth_split_per_tier,
        tx_power_in_w_per_mbs,
        cfg,
        tier_per_mbs,
    )[0]

    for _ in range(6):  # sweep cap; the ascent converges in 2 sweeps in every run
        improved = False
        for tn_share in np.linspace(0.5, 0.9, 9):  # bandwidth split
            split = np.array([tn_share, 1 - tn_share])
            utility = network_utility(
                sinr_db_ue_by_mbs,
                association_per_ue,
                split,
                tx_power_in_w_per_mbs,
                cfg,
                tier_per_mbs,
            )[0]
            if utility > best_utility + 1e-9:
                best_utility = utility
                bandwidth_split_per_tier = split
                improved = True

        ue_cnt_per_mbs = np.bincount(association_per_ue, minlength=n_mbs)  # k_j, Eq. (4)
        for cell in np.where((tier_per_mbs == TIER_TN) & (tx_power_in_w_per_mbs > 0) & (ue_cnt_per_mbs == 0))[
            0
        ]:  # switch off empty cells
            candidate_power_in_w_per_mbs = tx_power_in_w_per_mbs.copy()
            candidate_power_in_w_per_mbs[cell] = 0.0
            utility = network_utility(
                sinr_db_ue_by_mbs,
                association_per_ue,
                bandwidth_split_per_tier,
                candidate_power_in_w_per_mbs,
                cfg,
                tier_per_mbs,
            )[0]

            if utility > best_utility + 1e-9:
                best_utility = utility
                tx_power_in_w_per_mbs = candidate_power_in_w_per_mbs
                improved = True

        if not improved:
            break

    return association_per_ue, bandwidth_split_per_tier, tx_power_in_w_per_mbs
