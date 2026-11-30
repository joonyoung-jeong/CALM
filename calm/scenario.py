"""UE mobility, 3GPP channels (38.901 UMa/RMa terrestrial, 38.811 LEO), and the
ground-truth_dict failure mechanisms: T310/N310/N311 radio-link monitoring
(TS 38.331/38.133) and executed A3 handovers whose too-late execution is a HOF
(TR 36.839)."""

import numpy as np

TIER_TN = 0  # terrestrial cell
TIER_NTN = 1  # LEO satellite

# Radio-link monitoring. TS 38.133 Sec. 8.1 defines Qout/Qin as 10% / 2% hypothetical PDCCH BLER;
# -8 / -6 dB is the SINR mapping used in 3GPP mobility evaluations (TR 36.839 Sec. 5).
QOUT_SINR_DB = -8.0  # below: out-of-sync indication
QIN_SINR_DB = -6.0  # above: in-sync indication

# RLF timers and counters, TS 38.331 RLF-TimersAndConstants:
#   n310 in {1,2,3,4,6,8,10,20}, t310 in {0,50,100,200,500,1000,2000,4000,6000} ms, n311 in {1..6,8,10}.
# With 250 ms slots: 6 out-of-sync slots start T310, T310 = 10 slots = 2.5 s, one in-sync slot recovers.
N310 = 6
T310_SLOTS = 10
N311 = 1

# A3 event, TS 38.331 ReportConfigNR: a3-Offset and hysteresis are configured in 0.5 dB steps over
# -15..15 dB; 3 dB offset is the TR 36.839 reference setting. TimeToTrigger includes ms256, i.e. one slot.
A3_OFFSET_DB = 3.0
A3_HYS_DB = 1.0
TTT_SLOTS = 1

# Orbital speed at 600 km, sqrt(GM / (R_E + h)) = 7.56 km/s (TR 38.821 LEO-600 scenario); used as the
# speed of the sub-satellite point across the field.
LEO_GROUND_SPEED_MPS = 7560.0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# TR 38.901 Table 7.4.2-1 (LoS probability) and Table 7.4.1-1 (path loss), h_UT = 1.5 m.
def los_prob_uma(dist_2d_m):
    d = np.maximum(dist_2d_m, 1e-3)
    return np.where(d <= 18.0, 1.0, 18.0 / d + (1.0 - 18.0 / d) * np.exp(-d / 63.0))


def pl_uma_los(dist_m, fc_ghz):
    d = np.maximum(dist_m, 1.0)
    return 28.0 + 22.0 * np.log10(d) + 20.0 * np.log10(fc_ghz)


def pl_uma_nlos(dist_m, fc_ghz):
    d = np.maximum(dist_m, 1.0)
    return np.maximum(
        13.54 + 39.08 * np.log10(d) + 20.0 * np.log10(fc_ghz), pl_uma_los(d, fc_ghz)
    )


def los_prob_rma(dist_2d_m):
    d = np.maximum(dist_2d_m, 1e-3)
    return np.where(d <= 10.0, 1.0, np.exp(-(d - 10.0) / 1000.0))


def pl_rma_los(dist_m, fc_ghz):
    """RMa LoS below the breakpoint distance; h = 5 m average building height (Table 7.4.1-1 note)."""
    d = np.maximum(dist_m, 1.0)
    h_building_m = 5.0
    a = min(0.03 * (h_building_m**1.72), 10.0)
    b = min(0.044 * (h_building_m**1.72), 14.77)
    c = 0.002 * np.log10(h_building_m)
    return (
        20.0 * np.log10(40.0 * np.pi * fc_ghz / 3.0)
        + 20.0 * np.log10(d)
        + a * np.log10(d)
        - b
        + c * d
    )


def pl_rma_nlos(dist_m, fc_ghz):
    """RMa NLoS with W = 20 m street width, h = 5 m, h_BS = 35 m, h_UT = 1.5 m (Table 7.4.1-1 defaults)."""
    d = np.maximum(dist_m, 1.0)
    street_w_m, h_building_m, h_bs_m, h_ut_m = 20.0, 5.0, 35.0, 1.5
    term_h_ut = 3.2 * (np.log10(11.75 * h_ut_m)) ** 2 - 4.97
    pl_nlos = (
        161.04
        - 7.1 * np.log10(street_w_m)
        + 7.5 * np.log10(h_building_m)
        - (24.37 - 3.7 * (h_building_m / h_bs_m) ** 2) * np.log10(h_bs_m)
        + (43.42 - 3.1 * np.log10(h_bs_m)) * (np.log10(d) - 3.0)
        + 20.0 * np.log10(fc_ghz)
        - term_h_ut
    )
    return np.maximum(pl_nlos, pl_rma_los(d, fc_ghz))


def ntn_clutter_db(elevation_deg):
    """Mean elevation-dependent clutter loss of the satellite link (dB).

    TR 38.811 Table 6.6.2-3 (suburban/rural, S band) gives 16-20 dB of clutter loss, but only on
    NLoS links, whose share falls from about 20% at 10 deg elevation to near zero at 90 deg
    (Table 6.6.1-1). This simulator does not draw a per-slot LoS state for the satellite, so it uses a
    smooth mean profile instead: 9 dB at 10 deg, 4 at 30, 1 at 60, 0 at 90, linear in between.
    The numbers are a modelling approximation, not table entries."""
    points = [(10.0, 9.0), (30.0, 4.0), (60.0, 1.0), (90.0, 0.0)]
    el = np.clip(elevation_deg, 10.0, 90.0)
    for (el_lo, loss_lo), (el_hi, loss_hi) in zip(points, points[1:]):
        if el <= el_hi:
            return loss_lo + (loss_hi - loss_lo) * (el - el_lo) / (el_hi - el_lo)


class Scenario:
    def __init__(self, cfg, ran_gen):
        self.cfg, self.ran_gen, self.dt_s = cfg, ran_gen, cfg.dt_s
        # n_tn cells on a grid, then the satellite (its geometry comes from the elevation angle)
        grid_side = int(np.ceil(np.sqrt(cfg.n_tn)))
        grid_step_m = cfg.area_m / (grid_side + 1)
        node_xy = [
            [(i + 1) * grid_step_m, (j + 1) * grid_step_m]
            for i in range(grid_side)
            for j in range(grid_side)
        ][: cfg.n_tn]
        node_xy += [[cfg.area_m * 0.5, cfg.area_m * 0.5]] * cfg.n_sat
        self.node_xy = np.asarray(node_xy, float)
        self.tier_per_node = np.array([TIER_TN] * cfg.n_tn + [TIER_NTN] * cfg.n_sat)
        self.node_tx_dbm = np.where(
            self.tier_per_node == TIER_TN, cfg.tx_per_re_dbm_tn, cfg.tx_per_re_dbm_sat
        ).astype(float)
        self.node_gain_dbi = np.where(
            self.tier_per_node == TIER_TN, cfg.gtx_tn_dbi, cfg.gtx_sat_dbi
        ).astype(float)
        self.n_nodes = len(node_xy)
        self.tn_nodes = np.arange(
            cfg.n_tn
        )  # TN node indices (also their column indices)
        self.sat_node = cfg.n_tn

        self.ue_xy = ran_gen.uniform(0, cfg.area_m, size=(cfg.n_ue, 2))
        heading_rad = ran_gen.uniform(0, 2 * np.pi, size=cfg.n_ue)
        self.ue_velocity = cfg.ue_speed_ms * np.stack(
            [np.cos(heading_rad), np.sin(heading_rad)], axis=1
        )
        self.ue_indoor = ran_gen.random(cfg.n_ue) < cfg.indoor_fraction
        self.tn_shadow_db = ran_gen.normal(
            0.0, cfg.sf_std_tn_db, size=(cfg.n_ue, self.n_nodes)
        )  # AR(1) shadow

        is_rma = cfg.scenario_type == "rma"
        self.los_prob_fn = los_prob_rma if is_rma else los_prob_uma
        self.pl_los_fn, self.pl_nlos_fn = (
            (pl_rma_los, pl_rma_nlos) if is_rma else (pl_uma_los, pl_uma_nlos)
        )
        # TR 38.901 Table 7.4.1-1 shadow std: UMa LoS 4 / NLoS 6 dB, RMa LoS 4 / NLoS 8 dB
        self.shadow_std_los_db, self.shadow_std_nlos_db = (
            (4.0, 8.0) if is_rma else (4.0, 6.0)
        )
        dist_2d_m = self.tn_distances_m()
        self.link_is_los = ran_gen.random(dist_2d_m.shape) < self.los_prob_fn(dist_2d_m)
        # O2I building penetration, TR 38.901 Sec. 7.4.3.1 and Table 7.4.3-2: high-loss / low-loss
        # models with sigma_P = 6.5 / 4.4 dB. The 30 / 15 dB means are the through-wall loss at 2 GHz
        # (22 / 12 dB) plus the average 0.5 dB/m indoor-distance term. The high/low mix is left to the
        # user by 38.901 (50/50 here) and, unlike 38.901, the mix is kept for RMa as well.
        is_high_loss = ran_gen.random(cfg.n_ue) < 0.5
        o2i_loss_db = np.maximum(
            0.0,
            ran_gen.normal(
                np.where(is_high_loss, 30.0, 15.0), np.where(is_high_loss, 6.5, 4.4)
            ),
        )
        self.o2i_loss_db = np.where(self.ue_indoor, o2i_loss_db, 0.0)

        self.sat_ground_x_m, self.sat_ground_y_m = (
            -1.5 * cfg.area_m,
            0.5 * cfg.area_m,
        )  # track starts west
        self.t310_remaining = np.zeros(cfg.n_ue, int)
        self.n310_count = np.zeros(cfg.n_ue, int)
        self.n311_count = np.zeros(cfg.n_ue, int)
        self.a3_hold_slots = np.zeros(cfg.n_ue, int)
        self.serving_cell = dist_2d_m.argmin(
            axis=1
        )  # nearest TN cell; executed handovers move it
        self.prev_serving_sinr_db = None
        self.last_rx_dbm_ue_by_node = self.last_sinr_db_ue_by_node = None

    def tn_distances_m(self):
        return np.linalg.norm(
            self.ue_xy[:, None, :] - self.node_xy[None, self.tn_nodes, :], axis=2
        )

    def step(self):
        cfg = self.cfg
        self.ue_xy = self.ue_xy + self.ue_velocity * self.dt_s
        for axis in range(2):  # bounce off the field edges
            out_of_bounds = (self.ue_xy[:, axis] < 0) | (
                self.ue_xy[:, axis] > cfg.area_m
            )
            self.ue_velocity[out_of_bounds, axis] *= -1
            self.ue_xy[:, axis] = np.clip(self.ue_xy[:, axis], 0, cfg.area_m)
        corr = cfg.shadow_corr
        self.tn_shadow_db = corr * self.tn_shadow_db + np.sqrt(
            1 - corr**2
        ) * self.ran_gen.normal(0.0, cfg.sf_std_tn_db, size=self.tn_shadow_db.shape)
        self.sat_ground_x_m += LEO_GROUND_SPEED_MPS * self.dt_s
        if self.sat_ground_x_m > 2.5 * cfg.area_m:
            self.sat_ground_x_m = -1.5 * cfg.area_m
        # slowly varying blockage: 5% of the UE-cell links redraw their LoS state each slot (paper)
        dist_2d_m = self.tn_distances_m()
        redraw = self.ran_gen.random(dist_2d_m.shape) < 0.05
        self.link_is_los = np.where(
            redraw,
            self.ran_gen.random(dist_2d_m.shape) < self.los_prob_fn(dist_2d_m),
            self.link_is_los,
        )

    def elevation_deg(self):
        cfg = self.cfg
        earth_r_km, altitude_km = cfg.earth_radius_km, cfg.sat_altitude_km
        dx_km = (self.sat_ground_x_m - 0.5 * cfg.area_m) / 1000.0
        dy_km = (self.sat_ground_y_m - 0.5 * cfg.area_m) / 1000.0
        central_angle_rad = float(np.sqrt(dx_km * dx_km + dy_km * dy_km)) / earth_r_km
        el_rad = np.arctan(
            (np.cos(central_angle_rad) - earth_r_km / (earth_r_km + altitude_km))
            / np.sin(central_angle_rad)
        )
        return float(np.clip(np.degrees(el_rad), 0.0, 90.0))

    def received_power_dbm(self):
        """Received power per resource element (dBm), UEs x nodes."""
        cfg = self.cfg
        rx_dbm_ue_by_node = np.full((cfg.n_ue, self.n_nodes), -300.0)
        # TN: 38.901 LoS/NLoS path loss, LoS-conditional shadow, O2I loss
        dist_m = np.maximum(self.tn_distances_m(), 1.0)
        path_loss_db = np.where(
            self.link_is_los,
            self.pl_los_fn(dist_m, cfg.fc_ghz),
            self.pl_nlos_fn(dist_m, cfg.fc_ghz),
        )
        path_loss_db += self.tn_shadow_db[:, self.tn_nodes] * np.where(
            self.link_is_los,
            self.shadow_std_los_db / cfg.sf_std_tn_db,
            self.shadow_std_nlos_db / cfg.sf_std_tn_db,
        )
        path_loss_db += self.o2i_loss_db[:, None]
        gain_db = (
            self.node_gain_dbi[self.tn_nodes][None, :] + cfg.gue_dbi - path_loss_db
        )
        rx_dbm_ue_by_node[:, self.tn_nodes] = (
            self.node_tx_dbm[self.tn_nodes][None, :] + gain_db
        )
        # LEO: free-space loss over the slant range, mean clutter loss, scintillation, elevation-
        # dependent shadow, building entry loss for indoor UEs (TR 38.811 Sec. 6.6 link budget terms)
        elevation_deg = self.elevation_deg()
        earth_r_km, altitude_km = cfg.earth_radius_km, cfg.sat_altitude_km
        el_rad = np.radians(elevation_deg)
        slant_range_km = np.sqrt(
            (earth_r_km + altitude_km) ** 2 - (earth_r_km * np.cos(el_rad)) ** 2
        ) - earth_r_km * np.sin(el_rad)
        fspl_db = (
            32.44 + 20 * np.log10(slant_range_km) + 20 * np.log10(cfg.fc_ghz * 1e3)
        )
        # scintillation: of order 1 dB at S band (TR 38.811 Sec. 6.6.6); modelled as N(0, 1.5 dB)
        scintillation_db = self.ran_gen.normal(0.0, 1.5, size=cfg.n_ue)
        # satellite shadow: TR 38.811 Table 6.6.2-3 (rural S band) has 0.7-1.8 dB in LoS and
        # 9-11.5 dB in NLoS; approximated by one std that falls from 6 dB at the horizon to 2 dB overhead
        sat_shadow_db = self.ran_gen.normal(
            0.0, max(2.0, 6.0 * (1.0 - elevation_deg / 90.0)), size=cfg.n_ue
        )
        gain_db = (
            self.node_gain_dbi[self.sat_node]
            + cfg.gue_dbi
            - fspl_db
            - ntn_clutter_db(elevation_deg)
            - scintillation_db
            - sat_shadow_db
            - self.o2i_loss_db
        )
        if elevation_deg <= 0.5:  # below the horizon
            gain_db = gain_db - 200.0
        rx_dbm_ue_by_node[:, self.sat_node] = cfg.tx_per_re_dbm_sat + gain_db
        self.last_rx_dbm_ue_by_node = rx_dbm_ue_by_node
        return rx_dbm_ue_by_node

    def compute_sinr_db(self):
        """SINR (dB), UEs x nodes; the tiers are orthogonal, so only intra-tier interference counts."""
        cfg = self.cfg
        rx_mw = 10 ** (self.received_power_dbm() / 10.0)
        noise_mw = 10 ** ((cfg.noise_psd_dbm_hz + 10.0 * np.log10(cfg.scs_hz)) / 10.0)
        sinr_lin = np.zeros_like(rx_mw)
        for tier_nodes in (self.tn_nodes, [self.sat_node]):
            tier_rx_mw = rx_mw[:, tier_nodes]
            sinr_lin[:, tier_nodes] = tier_rx_mw / (
                tier_rx_mw.sum(axis=1, keepdims=True) - tier_rx_mw + noise_mw
            )
        self.last_sinr_db_ue_by_node = 10 * np.log10(np.maximum(sinr_lin, 1e-12))
        return self.last_sinr_db_ue_by_node

    def ground_truth(self):
        """Advance radio-link monitoring and A3 handover state for this slot; return the true events
        (rlf_event, hof_event) and the risk indicators the estimator corrupts."""
        cfg = self.cfg
        ue_idx = np.arange(cfg.n_ue)
        sinr_db_ue_by_node, rx_dbm_ue_by_node = (
            self.last_sinr_db_ue_by_node,
            self.last_rx_dbm_ue_by_node,
        )
        serving_cell = self.serving_cell  # serving cell before this slot's handover
        serving_sinr_db = sinr_db_ue_by_node[ue_idx, serving_cell]
        out_of_sync = serving_sinr_db < QOUT_SINR_DB
        in_sync = serving_sinr_db > QIN_SINR_DB

        # T310/N310/N311: N310 consecutive out-of-sync indications start T310, N311 in-sync indications
        # stop it, and expiry declares RLF (TS 38.331 Sec. 5.3.10)
        t310_running = self.t310_remaining > 0
        self.n310_count = np.where(
            t310_running, self.n310_count, np.where(out_of_sync, self.n310_count + 1, 0)
        )
        start_t310 = ~t310_running & (self.n310_count >= N310)
        self.t310_remaining = np.where(start_t310, T310_SLOTS, self.t310_remaining)
        t310_running = self.t310_remaining > 0
        self.n311_count = np.where(
            t310_running, np.where(in_sync, self.n311_count + 1, 0), 0
        )
        recovered = t310_running & (self.n311_count >= N311)
        self.t310_remaining = np.where(recovered, 0, self.t310_remaining)
        self.n310_count = np.where(recovered, 0, self.n310_count)
        t310_ticking = self.t310_remaining > 0
        self.t310_remaining = np.maximum(self.t310_remaining - 1, 0)
        rlf_event = t310_ticking & ~recovered & (self.t310_remaining == 0)
        self.n310_count = np.where(rlf_event, 0, self.n310_count)
        self.n311_count = np.where(rlf_event, 0, self.n311_count)

        # A3 event held for TTT slots executes a handover to the best neighbour; an A2-style emergency
        # handover fires when the serving link is within 3 dB of Qout and any better cell exists. A
        # handover that fires after the link is already out of sync is a too-late handover, i.e. a HOF.
        neighbour_sinr_db = sinr_db_ue_by_node[:, self.tn_nodes].copy()
        neighbour_sinr_db[ue_idx, serving_cell] = -1e9
        best_neighbour_sinr_db = neighbour_sinr_db.max(axis=1)
        best_neighbour_cell = neighbour_sinr_db.argmax(axis=1)
        a3_condition = (
            best_neighbour_sinr_db > serving_sinr_db + A3_OFFSET_DB + A3_HYS_DB
        )
        self.a3_hold_slots = np.where(a3_condition, self.a3_hold_slots + 1, 0)
        emergency = (serving_sinr_db < QOUT_SINR_DB + 3.0) & (
            best_neighbour_sinr_db > serving_sinr_db
        )
        handover_now = (self.a3_hold_slots >= TTT_SLOTS) | emergency
        hof_event = handover_now & out_of_sync
        self.serving_cell = np.where(handover_now, best_neighbour_cell, serving_cell)
        self.a3_hold_slots = np.where(handover_now, 0, self.a3_hold_slots)

        # risk indicators (paper Sec. II-C): RLM progress toward RLF, A3 margin toward a handover,
        # remaining TN dwell extrapolated from the SINR trend and capped at 5 T_min
        rlf_risk = np.clip(self.n310_count / N310, 0, 1) * 0.5 + np.clip(
            1.0 - self.t310_remaining / T310_SLOTS, 0, 1
        ) * 0.5 * (self.t310_remaining > 0)
        hof_risk = sigmoid(
            (best_neighbour_sinr_db - serving_sinr_db - A3_OFFSET_DB) / 2.0
        )
        sinr_trend_db = (
            np.zeros(cfg.n_ue)
            if self.prev_serving_sinr_db is None
            else serving_sinr_db - self.prev_serving_sinr_db
        )
        self.prev_serving_sinr_db = serving_sinr_db.copy()
        dwell_slots = np.where(
            sinr_trend_db < -1e-3,
            (serving_sinr_db - QOUT_SINR_DB) / (-sinr_trend_db + 1e-3),
            cfg.T_min_slots * 5,
        )
        dwell_slots = np.clip(dwell_slots, 0, cfg.T_min_slots * 5)
        fallback_needed = (
            rx_dbm_ue_by_node[:, self.tn_nodes].max(axis=1) < cfg.rsrp_min_dbm
        ).astype(float)  # no TN above the floor
        return {
            "p_R": rlf_risk,
            "p_H": hof_risk,
            "tn_dwell_time": dwell_slots,
            "fallback_necessity_score": fallback_needed,
            "rlf_event": rlf_event,
            "hof_event": hof_event,
            "serving_rsrp_dbm": rx_dbm_ue_by_node[
                ue_idx, serving_cell
            ],  # 38.304 relaxation baseline
            "a3_neigh_margin": (best_neighbour_sinr_db - serving_sinr_db).astype(
                np.float32
            ),
        }  # PCHO baseline
