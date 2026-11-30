# 3GPP documents referred to below
# - TR 38.901  Study on channel model for frequencies from 0.5 to 100 GHz
# - TR 38.811  Study on NR to support non-terrestrial networks
# - TR 38.821  Solutions for NR to support non-terrestrial networks
# - TR 38.840  Study on UE power saving in NR
# - TS 38.331  NR; Radio Resource Control (RRC); protocol specification
# - TS 38.304  NR; UE procedures in idle mode and RRC inactive state
# BLASTER: Alam et al., arXiv:2410.06700, whose system model this simulator reproduces

from dataclasses import dataclass


@dataclass
class Config:
    # Configs for scenario, following TR 38.901 Table 7.2-1 and TR 38.821
    scenario_type: str = "uma"  # "uma" / "rma": TR 38.901 Table 7.2-1 scenarios
    n_ue: int = 60  # K = 60 UEs, as in Table I of my paper
    n_tn: int = 7  # 7 MBSs, as in Table I of my paper
    n_sat: int = 1  # one LEO satellite, the single-satellite scenario of TR 38.821
    area_m: float = 2000.0  # field side in m; with 7 MBSs on a 3x3 grid the cell spacing is area/4,
    # i.e. 500 m for UMa as in TR 38.901 Table 7.2-1 and BLASTER Table II; the RMa
    # runs use 7000 m, i.e. 1750 m, close to the 1732 m RMa inter-site distance of Table 7.2-3
    # 80% indoor, as in Table I of my paper, TR 38.901 Table 7.2-1 UMa and BLASTER Table II
    indoor_fraction: float = 0.8
    ue_speed_ms: float = 25.0  # 25 m/s, as in Table I of my paper; the RMa runs use 35 m/s

    # Configs for timescales, tied to the TS 38.331 t310 and TimeToTrigger values
    n_slow_slots: int = 200  # 200 slow slots, as in Table I of my paper
    n_fast_slots_per_slow_slot: int = 10  # H_f = 10 fast slots per slow slot, as in Table I of my paper
    # a unit time for a fast slot, T_f = 250 ms as in Table I of my paper, so that T310 = 10 slots = 2.5 s
    dt_s: float = 0.25
    # lies between the ms2000 and ms4000 values of the TS 38.331 t310 enumeration and one slot
    # of time-to-trigger approximates the ms256 value of TimeToTrigger

    # Configs for radio link monitoring and the A3 handover, Table I of my paper
    q_out_sinr_db: float = -8.0  # Qout; TS 38.133 Sec. 8.1 defines it as 10% PDCCH BLER, -8 dB is the TR 36.839 mapping
    q_in_sinr_db: float = -6.0  # Qin; 2% PDCCH BLER, -6 dB likewise
    n310: int = 6  # out-of-sync indications that start T310, TS 38.331 enum {1,2,3,4,6,8,10,20}
    # T310 = 10 slots = 2.5 s, between the ms2000 and ms4000 values of the TS 38.331 t310 enumeration
    t310_slots: int = 10
    n311: int = 1  # in-sync indications that stop T310, TS 38.331 enum {1..6,8,10}
    a3_offset_db: float = 3.0  # a3-Offset, the TR 36.839 reference setting; TS 38.331 allows 0.5 dB steps
    a3_hysteresis_db: float = 1.0  # A3 hysteresis
    ttt_slots: int = 1  # time-to-trigger, one slot = 250 ms ~ the ms256 value of TimeToTrigger

    # Configs for band and link budget, following BLASTER Table II and TR 38.821 Table 6.1.1.1-1
    bandwidth_hz: float = 40e6  # W = 40 MHz, as in Table I of my paper and BLASTER Table II
    # carrier frequency, S band 2 GHz as in Table I of my paper, BLASTER Table II and TR 38.821 Table 6.1.1.1-1
    fc_ghz: float = 2.0
    scs_hz: float = 15e3  # subcarrier spacing, from BLASTER Table II and the TR 38.821 S-band numerology
    noise_psd_dbm_hz: float = -174.0  # AWGN power spectral density, from BLASTER Table II
    tn_tx_power_per_re_dbm: float = 17.7  # macro BS transmit power per resource element, from BLASTER Table II
    sat_tx_power_per_re_dbm: float = 15.8  # LEO transmit power per resource element, from BLASTER Table II
    tn_tx_antenna_gain_dbi: float = 14.0  # macro BS antenna gain G_TX, from BLASTER Table II
    # satellite antenna gain G_TX, from BLASTER Table II and TR 38.821 Table 6.1.1.1-1
    sat_tx_antenna_gain_dbi: float = 30.0
    # handheld UE antenna gain G_UE, from BLASTER Table II and TR 38.821 Table 6.1.1.1-3
    ue_antenna_gain_dbi: float = 0.0
    rsrp_min_dbm: float = -120.0  # RSRP_min, the coverage and association floor, from BLASTER Table II

    # Configs for terrestrial shadow fading, following TR 38.901 Table 7.4.1-1
    sf_std_tn_db: float = 6.0  # sigma_NLoS = 6 dB, and sigma_LoS = 4 dB by rescaling in scenario.py, as in Table I
    # of my paper and TR 38.901 Table 7.4.1-1 UMa; BLASTER Table II uses 4-8 dB
    shadow_corr: float = 0.96  # AR(1) correlation across 250 ms slots, chosen so that the shadow evolves smoothly
    # on the slot timescale. At 25 m/s this is a ~150 m decorrelation distance,
    # within the range of macro-cell measurements but above the 37 m (UMa LoS)
    # and 50 m (NLoS) of TR 38.901 Table 7.5-6

    # Configs for the satellite link, following TR 38.811 Table 6.6.1-1 (LoS probability) and
    # Table 6.6.2-2 / 6.6.2-3 (S band shadow std and clutter loss), one value per reference elevation
    # angle 10, 20, ..., 90 deg; the UE takes the value of the nearest reference angle (Sec. 6.6.1-6.6.2).
    # UMa uses the urban tables, RMa the suburban and rural tables; CL is 0 dB on a LoS link (Eq. 6.6-4)
    sat_elevation_grid_deg: tuple = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0)
    sat_los_prob_uma_per_elevation: tuple = (0.246, 0.386, 0.493, 0.613, 0.726, 0.805, 0.919, 0.968, 0.992)
    sat_shadow_std_los_uma_db_per_elevation: tuple = (4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0)
    sat_shadow_std_nlos_uma_db_per_elevation: tuple = (6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0)
    sat_clutter_uma_db_per_elevation: tuple = (34.3, 30.9, 29.0, 27.7, 26.8, 26.2, 25.8, 25.5, 25.5)
    sat_los_prob_rma_per_elevation: tuple = (0.782, 0.869, 0.919, 0.929, 0.935, 0.940, 0.949, 0.952, 0.998)
    sat_shadow_std_los_rma_db_per_elevation: tuple = (1.79, 1.14, 1.14, 0.92, 1.42, 1.56, 0.85, 0.72, 0.72)
    sat_shadow_std_nlos_rma_db_per_elevation: tuple = (8.93, 9.08, 8.78, 10.25, 10.56, 10.74, 10.17, 11.52, 11.52)
    sat_clutter_rma_db_per_elevation: tuple = (19.52, 18.17, 18.42, 18.28, 18.63, 17.68, 16.50, 16.30, 16.30)

    # Configs for the LEO orbit, following TR 38.821 Table 4.2-2
    # LEO at 600 km, as in Table I of my paper and TR 38.821 Table 4.2-2 and Table 6.1.1.1-1
    sat_altitude_km: float = 600.0
    earth_radius_km: float = 6371.0

    # Configs for service delay, following TR 38.821 Table 4.2-2
    tn_delay_ms: float = 5.0  # TN delay 5 ms, as in Table I of my paper
    ntn_delay_ms: float = (
        30.0  # NTN delay 30 ms, as in Table I of my paper: TR 38.821 Table 4.2-2 gives a max round-trip
    )
    # propagation delay of 25.77 ms for the LEO-600 transparent payload, i.e. ~12.9 ms one way, plus the core
    d_max_ms: float = 20.0  # deadline D_max = 20 ms, as in Table I of my paper

    # Configs for network-side energy, Eq. (10) of my paper in the EARTH-model form of Auer et al. 2011
    p_baseline_w: float = 100.0  # P0 = 100 W, the baseline drawn even when the cell is off
    p_static_w: float = 130.0  # psi_j = 130 W, the static power of an active cell; the EARTH macro
    # values are ~75 W asleep and ~130 W active
    lambda_T: float = 0.02  # lambda_T, the weight of TN energy in U_net of Eq. (25); scales E_TN ~1600 W to ~32,
    # a secondary term next to the sum-log-rate term of ~900
    log_rate_offset: float = 1e-3  # delta in log(R + delta) of U_net, Eq. (25), keeping the utility finite for a UE
    # with zero rate; negligible next to rates of ~1e6 bit/s

    # Configs for UE control cost C_C, Eq. (20) of my paper, anchored to TR 38.840 Sec. 8.1
    # TR 38.840 Sec. 8.1 gives slot-average powers relative to deep sleep = 1 (Table 18: PDCCH-only 100,
    # PDCCH+PDSCH 300, UL 250 at 0 dBm / 700 at 23 dBm; Table 22: intra-frequency measurement 150-170;
    # Sec. 8.1.4.2: RF retuning at the micro-sleep power of Table 18, 45 units x 0.5 ms). The mapping of
    # events to these states and the rounding are my paper's (Sec. II-F); Sec. IV-D sweeps the weights.
    e_meas: float = 1.0  # one measurement occasion: 50-70 units/slot above PDCCH-only over
    # ~4 slots, normalised to 1
    e_report: float = 2.0  # one UL report: a single UL slot (250-700)
    e_scan: float = 1.5  # inter-frequency scan: measurement plus gap and RF retuning
    e_probe: float = 3.0  # NTN probe: asynchronous 5 ms SMTC window plus retuning
    e_cho: float = 2.5  # CHO preparation: DL reconfiguration + UL complete (300 + 250-700)
    e_rrc: float = 2.0  # other RRC transmission: one UL slot

    # Configs for the objective weights and preparation values of my paper
    rho_C: float = 1.0  # rho_C = 1, the price of UE control cost, as in Table I of my paper; swept in Fig. 3
    rho_N: float = 1.0  # rho_N, the price of unnecessary NTN use, set equal to rho_C; an operator knob (Sec. III-C)
    kappa_R: float = 50.0  # kappa_R, the value of averting an RLF; kappa_R > kappa_H since RLF recovery takes longer.
    kappa_H: float = 40.0  # kappa_H, the value of averting a HOF. Both enter only through the thresholds of
    # Eq. (38), (40), so their scale is absorbed into rho_C, which Fig. 3 sweeps
    horizon: int = 3  # H = 3, the reuse window of the proactive variant, as in Table I of my paper

    # Configs for the TN-stability indicator I^st, Eq. (21) of my paper, and the fallback threshold
    epsilon_R: float = 0.15  # epsilon_R, the RLF-risk threshold of I^st; kept across every scenario without retuning
    epsilon_H: float = 0.15  # epsilon_H, the HOF-risk threshold of I^st; same
    T_min_slots: float = 3.0  # T_min, 0.75 s of predicted TN dwell, equal to cho_ready_slots: suppress measurement
    # only while the link is expected to outlast a CHO preparation
    epsilon_fb: float = 0.5  # epsilon_fb, FallbackNTN fires when the predicted fallback need reaches this; the
    # majority threshold of a 0/1 flag

    # Configs for the fast-layer rules, Sec. II-F and III-B of my paper
    M_H: float = 0.9  # M_H, share of HOF risk a prepared CHO candidate absorbs, Eq. (30);
    # absorbed into the threshold scale that rho_C sweeps in Fig. 3
    M_N: float = 0.9  # M_N, share of RLF risk a probed NTN candidate absorbs, Eq. (32); same
    meas_level_suppress: float = 0.2  # SuppressMeas of Eq. (34) in measurement units per slot: the
    # measurement period stretched about 5x; serving-cell RLM stays on
    meas_level_keep: float = 1.0  # KeepTN, the default measurement level, the unit of C_C
    meas_level_enhance: float = 2.0  # EnhanceMeas, doubled measurement under risk

    # Configs for risk estimator noise, Sec. IV-A of my paper
    predictor_noise: float = 0.5  # logit-domain noise std of the risk estimate; noise_sweep.py sweeps 0 to 2.0
    # extra noise after a slot with suppressed measurement, roughly doubling the std
    suppress_noise_penalty: float = 0.6

    # Configs for interruption per failure, Eq. (23) of my paper
    tau_prepared_fail: float = 0.05  # tau for a failure absorbed by a prepared candidate: a handover interruption
    # of tens of ms against seconds of RLF recovery
    tau_unprepared_fail: float = 1.0  # tau for an unmitigated failure, the unit

    # Configs for the graded CHO mitigation of my paper
    m_cho_max: float = 0.95  # the max probability that a prepared candidate averts the failure; 5% is left for
    # execution failures such as RACH
    cho_ready_slots: float = 3.0  # the lead time in slots at which that probability is reached, 0.75 s of RRC exchange

    # Configs for the PCHO baseline of Lee et al. 2020
    pcho_pred_horizon: int = 4  # slots (1 s at dt_s = 0.25) the A3 margin is extrapolated ahead

    # Configs for the measurement relaxation baseline of TS 38.304 Sec. 5.2.4.9
    s_search_delta_p_db: float = 6.0  # s-SearchDeltaP, TS 38.331 enum {dB3, dB6, dB9, dB12, dB15}
    t_search_delta_p_s: float = 5.0  # t-SearchDeltaP, TS 38.331 enum {s5, s10, s20, ..., s300}
    s_search_thresh_p_db: float = 8.0  # s-SearchThresholdP, ReselectionThreshold 0..31 in 2 dB steps
    relax_use_low_mobility: bool = True  # TS 38.304 low-mobility criterion
    relax_use_cell_edge: bool = True  # TS 38.304 not-at-cell-edge criterion (both: AND, as with
    # combineRelaxedMeasCondition)

    seed: int = 0
