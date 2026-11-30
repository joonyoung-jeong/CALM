import numpy as np

TIER_TN = 0  # terrestrial MBS
TIER_NTN = 1  # satellite MBS. It can be other platforms later. maybe..

# Orbital speed at 600 km, sqrt(GM / (R_E + h)) = 7.56 km/s (TR 38.821 LEO-600 scenario)
LEO_ORBITAL_SPEED_MPS = 7560.0
# minimum elevation angle of the satellite-UE service link, TR 38.821 Table 4.2-2; the satellite is not visible
# below it (the 1,932 km maximum satellite-UE distance of the same table)
MIN_ELEVATION_DEG = 10.0


def sigmoid(x):
    y = 1.0 / (1.0 + np.exp(-x))
    return y


# TR 38.901 Table 7.4.2-1 (LoS probability) and Table 7.4.1-1 (path loss), h_UT = 1.5 m.
def uma_los_prob(dist_2d_m):
    d = np.maximum(dist_2d_m, 1e-3)
    los_prob = np.where(d <= 18.0, 1.0, 18.0 / d + (1.0 - 18.0 / d) * np.exp(-d / 63.0))
    return los_prob


def uma_los_pl(
    dist_2d_m, fc_ghz
):  # UMa LoS, PL1 up to the breakpoint d'BP and PL2 beyond, h_BS = 25 m, h_UT = 1.5 m (Table 7.4.1-1)
    d_2d_m = np.maximum(dist_2d_m, 10.0)  # TR 38.901 Table 7.4.1-1 is valid for d2D >= 10 m
    h_bs_m = 25.0
    h_ut_m = 1.5
    d_3d_m = np.sqrt(d_2d_m**2 + (h_bs_m - h_ut_m) ** 2)  # d3D, TR 38.901 Figure 7.4.1-1
    d_bp_m = 4.0 * (h_bs_m - 1.0) * (h_ut_m - 1.0) * fc_ghz * 1e9 / 3.0e8  # d'BP, Note 1, h_E = 1 m since h_UT < 13 m
    pl1_db = 28.0 + 22.0 * np.log10(d_3d_m) + 20.0 * np.log10(fc_ghz)
    pl2_db = (
        28.0 + 40.0 * np.log10(d_3d_m) + 20.0 * np.log10(fc_ghz) - 9.0 * np.log10(d_bp_m**2 + (h_bs_m - h_ut_m) ** 2)
    )
    path_loss_db = np.where(d_2d_m <= d_bp_m, pl1_db, pl2_db)
    return path_loss_db


def uma_nlos_pl(dist_2d_m, fc_ghz):  # UMa NLoS, h_BS = 25 m, h_UT = 1.5 m (Table 7.4.1-1)
    d_2d_m = np.maximum(dist_2d_m, 10.0)  # TR 38.901 Table 7.4.1-1 is valid for d2D >= 10 m
    h_bs_m = 25.0
    h_ut_m = 1.5
    d_3d_m = np.sqrt(d_2d_m**2 + (h_bs_m - h_ut_m) ** 2)  # d3D, TR 38.901 Figure 7.4.1-1
    path_loss_db = np.maximum(13.54 + 39.08 * np.log10(d_3d_m) + 20.0 * np.log10(fc_ghz), uma_los_pl(d_2d_m, fc_ghz))
    return path_loss_db


def rma_los_prob(dist_2d_m):
    d = np.maximum(dist_2d_m, 1e-3)
    los_prob = np.where(d <= 10.0, 1.0, np.exp(-(d - 10.0) / 1000.0))
    return los_prob


def rma_breakpoint_m(fc_ghz):  # dBP = 2 pi h_BS h_UT fc / c, Note 5 of Table 7.4.1-1, h_BS = 35 m, h_UT = 1.5 m
    d_bp_m = 2.0 * np.pi * 35.0 * 1.5 * fc_ghz * 1e9 / 3.0e8
    return d_bp_m


def rma_los_pl(
    dist_2d_m, fc_ghz
):  # RMa LoS, PL1 up to the breakpoint dBP and PL2 beyond, h = 5 m, h_BS = 35 m, h_UT = 1.5 m
    d_2d_m = np.maximum(dist_2d_m, 10.0)  # TR 38.901 Table 7.4.1-1 is valid for d2D >= 10 m
    h_building_m = 5.0
    h_bs_m = 35.0
    h_ut_m = 1.5
    d_3d_m = np.sqrt(d_2d_m**2 + (h_bs_m - h_ut_m) ** 2)  # d3D, TR 38.901 Figure 7.4.1-1
    d_bp_m = rma_breakpoint_m(fc_ghz)
    a = min(0.03 * (h_building_m**1.72), 10.0)
    b = min(0.044 * (h_building_m**1.72), 14.77)
    c = 0.002 * np.log10(h_building_m)
    pl1_db = (
        20.0 * np.log10(40.0 * np.pi * fc_ghz / 3.0) + 20.0 * np.log10(d_3d_m) + a * np.log10(d_3d_m) - b + c * d_3d_m
    )
    pl1_at_bp_db = (
        20.0 * np.log10(40.0 * np.pi * fc_ghz / 3.0) + 20.0 * np.log10(d_bp_m) + a * np.log10(d_bp_m) - b + c * d_bp_m
    )
    pl2_db = pl1_at_bp_db + 40.0 * np.log10(d_3d_m / d_bp_m)  # PL1(dBP) + 40 log10(d3D / dBP), as written in the table
    path_loss_db = np.where(d_2d_m <= d_bp_m, pl1_db, pl2_db)
    return path_loss_db


def uma_los_shadow_std_db(dist_2d_m, fc_ghz):  # sigma_SF of UMa LoS, 4 dB for PL1 and PL2 (Table 7.4.1-1)
    shadow_std_db = np.full(np.shape(dist_2d_m), 4.0)
    return shadow_std_db


def rma_los_shadow_std_db(dist_2d_m, fc_ghz):  # sigma_SF of RMa LoS, 4 dB for PL1 and 6 dB for PL2 (Table 7.4.1-1)
    shadow_std_db = np.where(np.maximum(dist_2d_m, 10.0) <= rma_breakpoint_m(fc_ghz), 4.0, 6.0)
    return shadow_std_db


def rma_nlos_pl(dist_2d_m, fc_ghz):  # RMa NLoS, W = 20 m, h = 5 m, h_BS = 35 m, h_UT = 1.5 m (Table 7.4.1-1 defaults)
    d_2d_m = np.maximum(dist_2d_m, 10.0)  # TR 38.901 Table 7.4.1-1 is valid for d2D >= 10 m
    street_w_m = 20.0
    h_building_m = 5.0
    h_bs_m = 35.0
    h_ut_m = 1.5
    d_3d_m = np.sqrt(d_2d_m**2 + (h_bs_m - h_ut_m) ** 2)  # d3D, TR 38.901 Figure 7.4.1-1
    term_h_ut = 3.2 * (np.log10(11.75 * h_ut_m)) ** 2 - 4.97
    pl_nlos = (
        161.04
        - 7.1 * np.log10(street_w_m)
        + 7.5 * np.log10(h_building_m)
        - (24.37 - 3.7 * (h_building_m / h_bs_m) ** 2) * np.log10(h_bs_m)
        + (43.42 - 3.1 * np.log10(h_bs_m)) * (np.log10(d_3d_m) - 3.0)
        + 20.0 * np.log10(fc_ghz)
        - term_h_ut
    )
    path_loss_db = np.maximum(pl_nlos, rma_los_pl(d_2d_m, fc_ghz))
    return path_loss_db


# O2I loss through the external wall, PL_tw of TR 38.901 V17.0.0 Table 7.4.3-2 with the material losses of
# Table 7.4.3-1 (fc in GHz); the V19 update of the IRR glass loss would add 0.3 dB to the high-loss model at 2 GHz
def o2i_through_wall_loss_db(fc_ghz, is_high_loss):
    glass_db = 2.0 + 0.2 * fc_ghz
    irr_glass_db = 23.0 + 0.3 * fc_ghz
    concrete_db = 5.0 + 4.0 * fc_ghz
    low_loss_db = 5.0 - 10.0 * np.log10(0.3 * 10 ** (-glass_db / 10.0) + 0.7 * 10 ** (-concrete_db / 10.0))
    high_loss_db = 5.0 - 10.0 * np.log10(0.7 * 10 ** (-irr_glass_db / 10.0) + 0.3 * 10 ** (-concrete_db / 10.0))
    through_wall_loss_db = np.where(is_high_loss, high_loss_db, low_loss_db)
    return through_wall_loss_db


# building entry loss of ITU-R P.2109 Eq. (1)-(10) and Table 1, quoted in TR 38.811 Sec. 6.6.3 (fc in GHz, elevation
# of the path at the facade in deg); norm_quantile is F^-1(P) for the probability P that the loss is not exceeded
def building_entry_loss_db(fc_ghz, elevation_deg, norm_quantile, is_thermally_efficient):
    log_f = np.log10(fc_ghz)
    r = np.where(is_thermally_efficient, 28.19, 12.64)
    s = np.where(is_thermally_efficient, -3.00, 3.72)
    t = np.where(is_thermally_efficient, 8.48, 0.96)
    u = np.where(is_thermally_efficient, 13.5, 9.6)
    v = np.where(is_thermally_efficient, 3.8, 2.0)
    w = np.where(is_thermally_efficient, 27.8, 9.1)
    x = np.where(is_thermally_efficient, -2.9, -3.0)
    y = np.where(is_thermally_efficient, 9.4, 4.5)
    z = np.where(is_thermally_efficient, -2.1, -2.0)
    horizontal_median_db = r + s * log_f + t * log_f**2  # L_h, Eq. (9)
    elevation_correction_db = 0.212 * abs(elevation_deg)  # L_e, Eq. (10)
    a_db = norm_quantile * (u + v * log_f) + horizontal_median_db + elevation_correction_db  # A(P), Eq. (2), (5), (7)
    b_db = norm_quantile * (y + z * log_f) + w + x * log_f  # B(P), Eq. (3), (6), (8)
    c_db = -3.0  # C, Eq. (4)
    entry_loss_db = 10.0 * np.log10(10 ** (0.1 * a_db) + 10 ** (0.1 * b_db) + 10 ** (0.1 * c_db))  # Eq. (1)
    return entry_loss_db


# cfg: Config object
# ran_gen: the shared numpy Generator, created in Algorithm1 from cfg.seed
# Algorithm1 calls, per fast slot: advance_one_slot (move UEs and channels), compute_sinr_db (Eq. (7)),
# advance_rlm_and_ho_and_compute_risks (RLM and handovers react to the SINR); a slow slot calls only compute_sinr_db
class Scenario:
    def __init__(self, cfg, ran_gen):
        self.cfg = cfg
        self.ran_gen = ran_gen
        self.dt_s = cfg.dt_s  # T_f from the paper, one fast slot = 250 ms
        # TN cells on a square grid: points per side and their spacing (500 m UMa, 1750 m RMa)
        grid_pt_cnt_per_side = int(np.ceil(np.sqrt(cfg.n_tn)))
        grid_spacing_m = cfg.area_m / (grid_pt_cnt_per_side + 1)

        # TN MBS coordinates, x outer and y inner
        tn_coords = []
        for i in range(grid_pt_cnt_per_side):
            for j in range(grid_pt_cnt_per_side):
                tn_coords.append([(i + 1) * grid_spacing_m, (j + 1) * grid_spacing_m])
        tn_coords = tn_coords[: cfg.n_tn]
        self.tn_coords = np.asarray(tn_coords, float)

        # MBS indices over B from the paper: the TN cells first, then the satellite
        self.tier_per_mbs = np.array([TIER_TN] * cfg.n_tn + [TIER_NTN] * cfg.n_sat)
        self.n_mbs = cfg.n_tn + cfg.n_sat  # L = M + N from the paper
        self.tn_mbs = np.arange(cfg.n_tn)  # T from the paper
        self.sat_mbs = cfg.n_tn  # the one MBS in S from the paper; a single index because n_sat = 1

        # UE attributes: position, velocity, indoor flag, and TN shadow fading per UE-cell link
        self.ue_coords = ran_gen.uniform(0, cfg.area_m, size=(cfg.n_ue, 2))
        heading_rad = ran_gen.uniform(0, 2 * np.pi, size=cfg.n_ue)
        self.ue_velocity = cfg.ue_speed_ms * np.stack([np.cos(heading_rad), np.sin(heading_rad)], axis=1)
        self.is_indoor_per_ue = ran_gen.random(cfg.n_ue) < cfg.indoor_fraction
        self.tn_shadow_db = ran_gen.normal(0.0, cfg.sf_std_tn_db, size=(cfg.n_ue, cfg.n_tn))  # AR(1) shadow

        # select TN link model for the scenario type (TR 38.901)
        # shadow std from TR 38.901 Table 7.4.1-1: LoS 4 dB (RMa 6 dB beyond dBP), NLoS 8 dB RMa / 6 dB UMa
        is_rma = cfg.scenario_type == "rma"
        if is_rma:
            self.los_prob_fn = rma_los_prob
            self.pl_los_fn = rma_los_pl
            self.pl_nlos_fn = rma_nlos_pl
            self.shadow_std_los_fn = rma_los_shadow_std_db
            self.shadow_std_nlos_db = 8.0
            # TR 38.901 Sec. 7.4.3.1: only the low-loss model for RMa; high-loss glass is mostly in commercial buildings
            o2i_high_loss_fraction = 0.0
            indoor_depth_max_m = 10.0
        else:
            self.los_prob_fn = uma_los_prob
            self.pl_los_fn = uma_los_pl
            self.pl_nlos_fn = uma_nlos_pl
            self.shadow_std_los_fn = uma_los_shadow_std_db
            self.shadow_std_nlos_db = 6.0
            o2i_high_loss_fraction = 0.5  # 50% low / 50% high loss as in the TR 38.901 Table 7.8-1 calibration
            indoor_depth_max_m = 25.0

        # O2I loss: TR 38.901 Table 7.4.3-2, Eq. (5) of the paper
        is_high_loss = ran_gen.random(cfg.n_ue) < o2i_high_loss_fraction
        through_wall_loss_db = o2i_through_wall_loss_db(cfg.fc_ghz, is_high_loss)
        indoor_depth_m = np.minimum(
            ran_gen.uniform(0.0, indoor_depth_max_m, cfg.n_ue), ran_gen.uniform(0.0, indoor_depth_max_m, cfg.n_ue)
        )
        self.indoor_depth_m_per_ue = np.where(self.is_indoor_per_ue, indoor_depth_m, 0.0)  # d2D-in, 0 m outdoors
        indoor_loss_db = 0.5 * indoor_depth_m
        o2i_random_db = ran_gen.normal(0.0, np.where(is_high_loss, 6.5, 4.4))
        o2i_loss_db = through_wall_loss_db + indoor_loss_db + o2i_random_db
        self.o2i_loss_db = np.where(self.is_indoor_per_ue, o2i_loss_db, 0.0)

        # initial LoS state of each UE-cell link from d2D-out, TR 38.901 Table 7.4.2-1
        outdoor_dist_2d_m = self.compute_tn_outdoor_distances_m()
        self.is_los_ue_by_tn = ran_gen.random(outdoor_dist_2d_m.shape) < self.los_prob_fn(outdoor_dist_2d_m)

        # define one LEO pass. TR 38.821 Table 4.2-2
        earth_r_km = cfg.earth_radius_km
        orbit_r_km = cfg.earth_radius_km + cfg.sat_altitude_km
        min_elevation_rad = np.radians(MIN_ELEVATION_DEG)
        max_earth_central_angle_rad = np.arccos(earth_r_km / orbit_r_km * np.cos(min_elevation_rad)) - min_elevation_rad
        self.sat_ground_speed_mps = LEO_ORBITAL_SPEED_MPS * earth_r_km / orbit_r_km
        self.sat_ground_coords = np.array(
            [0.5 * cfg.area_m - max_earth_central_angle_rad * earth_r_km * 1000.0, 0.5 * cfg.area_m]
        )

        # satellite building entry loss: TR 38.811 Sec. 6.6.3 (ITU-R P.2109), Eq. (6) of the paper;
        # thermally efficient building where 38.901 drew high loss
        self.is_thermally_efficient_per_ue = is_high_loss
        self.entry_loss_norm_quantile_per_ue = ran_gen.standard_normal(cfg.n_ue)

        # define satellite link tables, referring to TR 38.811 Table 6.6.1-1 and 6.6.2-2 / 6.6.2-3
        if is_rma:
            self.sat_los_prob_per_elevation = np.array(cfg.sat_los_prob_rma_per_elevation)
            self.sat_shadow_std_los_db_per_elevation = np.array(cfg.sat_shadow_std_los_rma_db_per_elevation)
            self.sat_shadow_std_nlos_db_per_elevation = np.array(cfg.sat_shadow_std_nlos_rma_db_per_elevation)
            self.sat_clutter_db_per_elevation = np.array(cfg.sat_clutter_rma_db_per_elevation)
        else:
            self.sat_los_prob_per_elevation = np.array(cfg.sat_los_prob_uma_per_elevation)
            self.sat_shadow_std_los_db_per_elevation = np.array(cfg.sat_shadow_std_los_uma_db_per_elevation)
            self.sat_shadow_std_nlos_db_per_elevation = np.array(cfg.sat_shadow_std_nlos_uma_db_per_elevation)
            self.sat_clutter_db_per_elevation = np.array(cfg.sat_clutter_uma_db_per_elevation)

        # initial LoS state of each UE's satellite link at the nearest reference elevation, TR 38.811 Sec. 6.6.1
        sat_los_prob_per_ue = self.sat_los_prob_per_elevation[self.nearest_elevation_idx()]
        self.is_los_sat_per_ue = ran_gen.random(cfg.n_ue) < sat_los_prob_per_ue
        # initial satellite shadow per UE, a unit-variance AR(1) state scaled by the table std in compute_rx_power_dbm
        self.sat_shadow_unit_per_ue = ran_gen.standard_normal(cfg.n_ue)

        # define RLM and handover states per UE. TS 38.331 Sec. 5.3.10
        self.t310_remaining = np.zeros(cfg.n_ue, int)
        self.n310_cnt = np.zeros(cfg.n_ue, int)
        self.n311_cnt = np.zeros(cfg.n_ue, int)
        self.a3_hold_slots = np.zeros(cfg.n_ue, int)
        self.serving_cell = (
            None  # strongest TN cell at the first advance_rlm_and_ho_and_compute_risks call; executed handovers move it
        )

        # define caches of the last slot's values
        self.prev_serving_sinr_db = None
        self.last_rx_dbm_ue_by_mbs = None
        self.last_sinr_db_ue_by_mbs = None

    def compute_tn_distances_m(self):  # between a TN and a UE
        tn_distances_m = np.linalg.norm(self.ue_coords[:, None, :] - self.tn_coords[None, :, :], axis=2)
        return tn_distances_m

    def compute_tn_outdoor_distances_m(self):  # d2D-out = d2D - d2D-in, TR 38.901 Eq. (7.4-1)
        tn_outdoor_distances_m = np.maximum(self.compute_tn_distances_m() - self.indoor_depth_m_per_ue[:, None], 0.0)
        return tn_outdoor_distances_m

    # advance UEs, shadowing, the satellite and LoS states by one fast slot (T_f from the paper)
    def advance_one_slot(self):
        cfg = self.cfg
        self.ue_coords = self.ue_coords + self.ue_velocity * self.dt_s
        for axis in range(2):  # bounce off the field edges
            is_out_of_bounds = (self.ue_coords[:, axis] < 0) | (self.ue_coords[:, axis] > cfg.area_m)
            self.ue_velocity[is_out_of_bounds, axis] *= -1
            self.ue_coords[:, axis] = np.clip(self.ue_coords[:, axis], 0, cfg.area_m)

        # evolve TN shadow fading per UE-cell link, AR(1)
        corr = cfg.shadow_corr
        self.tn_shadow_db = corr * self.tn_shadow_db + np.sqrt(1 - corr**2) * self.ran_gen.normal(
            0.0, cfg.sf_std_tn_db, size=self.tn_shadow_db.shape
        )
        # evolve satellite shadow fading per UE, AR(1) with the same correlation
        self.sat_shadow_unit_per_ue = corr * self.sat_shadow_unit_per_ue + np.sqrt(
            1 - corr**2
        ) * self.ran_gen.standard_normal(cfg.n_ue)

        # move the sub-satellite point along x
        self.sat_ground_coords[0] += self.sat_ground_speed_mps * self.dt_s
        # each slot, 5% of the TN and satellite links redraw their LoS state, our modelling setup
        outdoor_dist_2d_m = self.compute_tn_outdoor_distances_m()
        is_redraw = self.ran_gen.random(outdoor_dist_2d_m.shape) < 0.05
        self.is_los_ue_by_tn = np.where(
            is_redraw,
            self.ran_gen.random(outdoor_dist_2d_m.shape) < self.los_prob_fn(outdoor_dist_2d_m),
            self.is_los_ue_by_tn,
        )
        is_redraw_sat = self.ran_gen.random(cfg.n_ue) < 0.05
        self.is_los_sat_per_ue = np.where(
            is_redraw_sat,
            self.ran_gen.random(cfg.n_ue) < self.sat_los_prob_per_elevation[self.nearest_elevation_idx()],
            self.is_los_sat_per_ue,
        )

    # compute the satellite elevation seen by each UE, for visibility, slant range, entry loss and the 38.811 tables
    def compute_elevation_deg(self):
        cfg = self.cfg
        earth_r_km = cfg.earth_radius_km
        orbit_r_km = cfg.earth_radius_km + cfg.sat_altitude_km
        ground_dist_km_per_ue = np.linalg.norm(self.ue_coords - self.sat_ground_coords, axis=1) / 1000.0
        earth_central_angle_rad_per_ue = ground_dist_km_per_ue / earth_r_km
        el_rad_per_ue = np.arctan2(
            np.cos(earth_central_angle_rad_per_ue) - earth_r_km / orbit_r_km, np.sin(earth_central_angle_rad_per_ue)
        )  # arctan2 so that the zenith (central angle 0) gives 90 deg
        elevation_deg_per_ue = np.clip(np.degrees(el_rad_per_ue), 0.0, 90.0)
        return elevation_deg_per_ue

    # find each UE's nearest reference elevation (TR 38.811 Sec. 6.6.1-6.6.2), to look up the satellite tables
    def nearest_elevation_idx(self):
        elevation_deg_per_ue = self.compute_elevation_deg()
        grid_deg = np.array(self.cfg.sat_elevation_grid_deg)
        nearest_idx_per_ue = np.argmin(np.abs(elevation_deg_per_ue[:, None] - grid_deg[None, :]), axis=1)
        return nearest_idx_per_ue

    # compute the RSRP of every MBS at every UE, per resource element, Eq. (5)-(6) from the paper
    def compute_rx_power_dbm(self):
        cfg = self.cfg
        rx_dbm_ue_by_mbs = np.full((cfg.n_ue, self.n_mbs), -300.0)

        # TN links, Eq. (5)
        dist_2d_m_ue_by_tn = self.compute_tn_distances_m()  # the PL functions floor it at 10 m and form d3D
        basic_path_loss_db_ue_by_tn = np.where(
            self.is_los_ue_by_tn,
            self.pl_los_fn(dist_2d_m_ue_by_tn, cfg.fc_ghz),
            self.pl_nlos_fn(dist_2d_m_ue_by_tn, cfg.fc_ghz),
        )  # PL^b
        shadow_fading_db_ue_by_tn = self.tn_shadow_db * np.where(
            self.is_los_ue_by_tn,
            self.shadow_std_los_fn(dist_2d_m_ue_by_tn, cfg.fc_ghz) / cfg.sf_std_tn_db,
            self.shadow_std_nlos_db / cfg.sf_std_tn_db,
        )  # SF, rescaled to the std of the LoS state

        # PL^b + SF + O2I, where the O2I loss is PL^tw + PL^in + N(0, sigma_p^2)
        total_loss_db_ue_by_tn = basic_path_loss_db_ue_by_tn + shadow_fading_db_ue_by_tn + self.o2i_loss_db[:, None]
        channel_gain_db_ue_by_tn = (
            cfg.tn_tx_antenna_gain_dbi + cfg.ue_antenna_gain_dbi - total_loss_db_ue_by_tn
        )  # Eq. (5)
        rx_dbm_ue_by_mbs[:, self.tn_mbs] = cfg.tn_tx_power_per_re_dbm + channel_gain_db_ue_by_tn  # Eq. (7)

        # satellite link, Eq. (6)
        elevation_deg_per_ue = self.compute_elevation_deg()  # theta_i
        earth_r_km = cfg.earth_radius_km
        orbit_r_km = cfg.earth_radius_km + cfg.sat_altitude_km
        el_rad_per_ue = np.radians(elevation_deg_per_ue)
        slant_range_km_per_ue = np.sqrt(
            orbit_r_km**2 - (earth_r_km * np.cos(el_rad_per_ue)) ** 2
        ) - earth_r_km * np.sin(el_rad_per_ue)  # TR 38.811 Eq. (6.6-3)

        # PL^b, free-space path loss, TR 38.811 Eq. (6.6-2), d in m, fc in GHz
        fspl_db_per_ue = 32.45 + 20 * np.log10(slant_range_km_per_ue * 1e3) + 20 * np.log10(cfg.fc_ghz)

        # scintillation loss, 0 dB at mid-latitudes (20-60 deg), TR 38.811 Sec. 6.6.6.1.4
        scintillation_loss_db = 0.0  # PL^s

        # clutter loss and shadow std of the nearest reference elevation angle, by the LoS state of each UE
        # (TR 38.811 Eq. 6.6-4 and Table 6.6.2-2 / 6.6.2-3; CL = 0 dB on a LoS link)
        elevation_idx_per_ue = self.nearest_elevation_idx()
        clutter_loss_db_per_ue = np.where(
            self.is_los_sat_per_ue, 0.0, self.sat_clutter_db_per_elevation[elevation_idx_per_ue]
        )  # CL
        sat_shadow_std_db_per_ue = np.where(
            self.is_los_sat_per_ue,
            self.sat_shadow_std_los_db_per_elevation[elevation_idx_per_ue],
            self.sat_shadow_std_nlos_db_per_elevation[elevation_idx_per_ue],
        )
        sat_shadow_fading_db_per_ue = sat_shadow_std_db_per_ue * self.sat_shadow_unit_per_ue  # SF

        sat_entry_loss_db_per_ue = np.where(
            self.is_indoor_per_ue,
            building_entry_loss_db(
                cfg.fc_ghz,
                elevation_deg_per_ue,
                self.entry_loss_norm_quantile_per_ue,
                self.is_thermally_efficient_per_ue,
            ),
            0.0,
        )  # PL^e

        sat_channel_gain_db_per_ue = (
            cfg.sat_tx_antenna_gain_dbi
            + cfg.ue_antenna_gain_dbi
            - fspl_db_per_ue
            - clutter_loss_db_per_ue
            - scintillation_loss_db
            - sat_shadow_fading_db_per_ue
            - sat_entry_loss_db_per_ue
        )  # Eq. (6)
        is_visible_per_ue = elevation_deg_per_ue >= MIN_ELEVATION_DEG  # not visible below the minimum elevation
        sat_channel_gain_db_per_ue = np.where(
            is_visible_per_ue, sat_channel_gain_db_per_ue, sat_channel_gain_db_per_ue - 200.0
        )
        rx_dbm_ue_by_mbs[:, self.sat_mbs] = cfg.sat_tx_power_per_re_dbm + sat_channel_gain_db_per_ue  # Eq. (7)

        self.last_rx_dbm_ue_by_mbs = rx_dbm_ue_by_mbs
        return rx_dbm_ue_by_mbs

    # compute the SINR of every MBS at every UE, Eq. (7) from the paper; the tiers use orthogonal bandwidth,
    # so only MBSs of the same tier interfere
    def compute_sinr_db(self):
        cfg = self.cfg
        rx_mw_ue_by_mbs = 10 ** (self.compute_rx_power_dbm() / 10.0)
        noise_mw_per_re = 10 ** ((cfg.noise_psd_dbm_hz + 10.0 * np.log10(cfg.scs_hz)) / 10.0)  # sigma^2

        sinr_lin_ue_by_mbs = np.zeros_like(rx_mw_ue_by_mbs)
        for tier_mbs in (self.tn_mbs, [self.sat_mbs]):
            tier_rx_mw_ue_by_mbs = rx_mw_ue_by_mbs[:, tier_mbs]
            tier_interference_mw_ue_by_mbs = tier_rx_mw_ue_by_mbs.sum(axis=1, keepdims=True) - tier_rx_mw_ue_by_mbs
            sinr_lin_ue_by_mbs[:, tier_mbs] = tier_rx_mw_ue_by_mbs / (
                tier_interference_mw_ue_by_mbs + noise_mw_per_re
            )  # Eq. (7)

        # -120 dB floor, reached only by the satellite below the minimum elevation
        self.last_sinr_db_ue_by_mbs = 10 * np.log10(np.maximum(sinr_lin_ue_by_mbs, 1e-12))
        return self.last_sinr_db_ue_by_mbs

    # advance the RLM of TS 38.331 Sec. 5.3.10 and the A3/emergency handovers by one fast slot, judge the RLF and
    # HOF events, and compute the risk indicators of Eq. (14)-(17) from the paper
    def advance_rlm_and_ho_and_compute_risks(self):
        cfg = self.cfg
        ue_idx = np.arange(cfg.n_ue)
        sinr_db_ue_by_mbs = self.last_sinr_db_ue_by_mbs
        rx_dbm_ue_by_mbs = self.last_rx_dbm_ue_by_mbs
        if self.serving_cell is None:  # initial attachment to the strongest TN cell (max RSRP)
            self.serving_cell = rx_dbm_ue_by_mbs[:, self.tn_mbs].argmax(axis=1)
        serving_cell = self.serving_cell  # serving cell before this slot's handover
        serving_sinr_db = sinr_db_ue_by_mbs[ue_idx, serving_cell]

        # out-of-sync below Qout, in-sync above Qin
        is_out_of_sync = serving_sinr_db < cfg.q_out_sinr_db
        is_in_sync = serving_sinr_db > cfg.q_in_sinr_db

        # advance the RLM by one slot. Please refer to TS 38.331 Sec. 5.3.10 and Sec. 7.1-7.3 for T310, N310 and N311.
        is_t310_running = self.t310_remaining > 0
        self.n310_cnt = np.where(
            is_t310_running,
            self.n310_cnt,
            np.where(is_out_of_sync, self.n310_cnt + 1, np.where(is_in_sync, 0, self.n310_cnt)),
        )
        is_t310_starting = ~is_t310_running & (self.n310_cnt >= cfg.n310)
        self.t310_remaining = np.where(is_t310_starting, cfg.t310_slots, self.t310_remaining)
        is_t310_running = self.t310_remaining > 0
        self.n311_cnt = np.where(
            is_t310_running,
            np.where(is_in_sync, self.n311_cnt + 1, np.where(is_out_of_sync, 0, self.n311_cnt)),
            0,
        )
        is_recovered = is_t310_running & (self.n311_cnt >= cfg.n311)
        self.t310_remaining = np.where(is_recovered, 0, self.t310_remaining)
        self.n310_cnt = np.where(is_recovered, 0, self.n310_cnt)
        is_t310_ticking = self.t310_remaining > 0
        self.t310_remaining = np.maximum(self.t310_remaining - 1, 0)
        is_rlf_event = is_t310_ticking & ~is_recovered & (self.t310_remaining == 0)
        self.n310_cnt = np.where(is_rlf_event, 0, self.n310_cnt)
        self.n311_cnt = np.where(is_rlf_event, 0, self.n311_cnt)
        # Eq. (15): read the counters before a handover resets them
        rlf_risk = np.clip(self.n310_cnt / cfg.n310, 0, 1) * 0.5 + np.clip(
            1.0 - self.t310_remaining / cfg.t310_slots, 0, 1
        ) * 0.5 * (self.t310_remaining > 0)

        # advance the A3/emergency handovers by one slot and judge the HOF events. Please refer to TS 38.331 Sec. 5.5.4.4 for A3.
        neighbour_sinr_db = sinr_db_ue_by_mbs[:, self.tn_mbs].copy()
        neighbour_sinr_db[ue_idx, serving_cell] = -1e9
        best_neighbour_sinr_db = neighbour_sinr_db.max(axis=1)
        best_neighbour_cell = neighbour_sinr_db.argmax(axis=1)
        is_a3_condition_met = best_neighbour_sinr_db > serving_sinr_db + cfg.a3_offset_db + cfg.a3_hysteresis_db
        self.a3_hold_slots = np.where(is_a3_condition_met, self.a3_hold_slots + 1, 0)
        is_emergency = (serving_sinr_db < cfg.q_out_sinr_db + 3.0) & (best_neighbour_sinr_db > serving_sinr_db)
        is_handover_now = (self.a3_hold_slots >= cfg.ttt_slots) | is_emergency
        is_hof_event = is_handover_now & is_out_of_sync
        self.serving_cell = np.where(is_handover_now, best_neighbour_cell, serving_cell)
        self.a3_hold_slots = np.where(is_handover_now, 0, self.a3_hold_slots)
        # a handover stops T310 and resets N310 and N311 (TS 38.331 Sec. 5.3.5.5.2 and Sec. 7.2)
        self.t310_remaining = np.where(is_handover_now, 0, self.t310_remaining)
        self.n310_cnt = np.where(is_handover_now, 0, self.n310_cnt)
        self.n311_cnt = np.where(is_handover_now, 0, self.n311_cnt)

        # compute the risk indicators of Eq. (14)-(17)
        hof_risk = sigmoid((best_neighbour_sinr_db - serving_sinr_db - cfg.a3_offset_db) / 2.0)
        sinr_trend_db = (
            np.zeros(cfg.n_ue) if self.prev_serving_sinr_db is None else serving_sinr_db - self.prev_serving_sinr_db
        )
        self.prev_serving_sinr_db = serving_sinr_db.copy()
        dwell_slots = np.clip(
            (serving_sinr_db - cfg.q_out_sinr_db) / np.maximum(-sinr_trend_db, 1e-3), 0, cfg.T_min_slots * 5
        )  # Eq. (17)
        fallback_needed = (rx_dbm_ue_by_mbs[:, self.tn_mbs].max(axis=1) < cfg.rsrp_min_dbm).astype(
            float
        )  # no TN above the floor
        results_dict = {
            "p_R": rlf_risk,
            "p_H": hof_risk,
            "tn_dwell_time": dwell_slots,
            "fallback_necessity_score": fallback_needed,
            "is_rlf_event": is_rlf_event,
            "is_hof_event": is_hof_event,
            "serving_rsrp_dbm": rx_dbm_ue_by_mbs[ue_idx, serving_cell],  # 38.304 relaxation baseline
            "a3_neigh_margin": (best_neighbour_sinr_db - serving_sinr_db).astype(np.float32),
        }  # PCHO baseline
        return results_dict
