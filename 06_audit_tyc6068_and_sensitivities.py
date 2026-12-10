#!/usr/bin/env python3
"""
Step 6: Targeted multi-epoch, line-by-line cross-instrument, parameter-sensitivity,
stellar-diffusion, Li/thermohaline, and engulfed-mass uncertainty audit for
TYC 6068-1392-1 / TYC 6068-1401-1 using ONLY public ESO Phase 3 data
(FEROS 2022-05-09 and ESPRESSO 114.27GE.001 epochs 2025-02-25, 2025-02-27, 2025-03-30;
strictly excluding proprietary 2026-04-02 data released 2027-04-02).
"""
from __future__ import annotations

import importlib.util
import io
import json
import pathlib
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from scipy import optimize, stats

import diff_spec_physics as dsp
import spec_measure as sm
import diff_spec_solver as dss

WORK_DIR = pathlib.Path("work")
DATA_DIR = pathlib.Path("data")

spec_03 = importlib.util.spec_from_file_location("run03", "03_run_eso_diff_spectroscopy.py")
m03 = importlib.util.module_from_spec(spec_03)
spec_03.loader.exec_module(m03)

spec_04 = importlib.util.spec_from_file_location("run04", "04_controls_calibration_and_audit.py")
m04 = importlib.util.module_from_spec(spec_04)
spec_04.loader.exec_module(m04)

PAIR_KEY = "5668675653202854528_5668676409117097984"

# Strictly public 114.27GE.001 ESPRESSO epochs for TYC 6068-1392-1 (star 1) & TYC 6068-1401-1 (star 2)
PUBLIC_ESPRESSO_EPOCHS = {
    "2025-02-25 (SNR~20)": (
        ["ADP.2025-03-04T09:41:18.526"],
        ["ADP.2025-03-04T09:41:18.532"],
    ),
    "2025-02-27 (SNR~41)": (
        ["ADP.2025-03-04T09:48:25.993"],
        ["ADP.2025-03-04T09:48:25.999"],
    ),
    "2025-03-30 (SNR~59)": (
        ["ADP.2025-04-29T07:24:22.178"],
        ["ADP.2025-04-29T07:24:22.164"],
    ),
    "3-Epoch Coadd (Feb-Mar25)": (
        [
            "ADP.2025-04-29T07:24:22.178",
            "ADP.2025-03-04T09:48:25.993",
            "ADP.2025-03-04T09:41:18.526",
        ],
        [
            "ADP.2025-04-29T07:24:22.164",
            "ADP.2025-03-04T09:48:25.999",
            "ADP.2025-03-04T09:41:18.532",
        ],
    ),
}


def run_epoch_with_step3(
    row_base: dict,
    dp1: list[str],
    dp2: list[str],
    eso_meta: dict,
    curated: pd.DataFrame,
    mask_waves: np.ndarray,
    mask_weights: np.ndarray,
) -> tuple[dict, pd.DataFrame, dict, dict]:
    """Run identical Step-3 pipeline on an explicit epoch list and also return line DataFrame + coadded spectra."""
    r_d = dict(row_base)
    r_d["instrument"] = "ESPRESSO"
    r_d["all_dps_1"] = list(dp1)
    r_d["all_dps_2"] = list(dp2)
    for dp in dp1 + dp2:
        sm.download_eso_fits(dp)
    res = m03.analyze_one_pair(r_d, eso_meta, curated, mask_waves, mask_weights)

    b1 = sm.coadd_star_spectra(dp1, "ESPRESSO", mask_waves, mask_weights, max_exp=10)
    b2 = sm.coadd_star_spectra(dp2, "ESPRESSO", mask_waves, mask_weights, max_exp=10)
    spec1, spec2 = m03.pick_best_overlap_band(b1, b2)
    raw_lines = sm.measure_twin_pair_lines(spec1, spec2, curated)
    clean_lines = m03.filter_clean_lines(raw_lines)
    return res, clean_lines, spec1, spec2


def compare_two_runs_lines(
    clean_A: pd.DataFrame,
    sol_A: dict,
    clean_B: pd.DataFrame,
    sol_B: dict,
    name_A: str,
    name_B: str,
) -> dict:
    """Line-by-line correlation & RMS between two spectroscopic measurements (e.g., Feb 27 vs Mar 30, ESPRESSO vs FEROS)."""
    la = sol_A["lines_df"][["wave", "ion", "ew_A", "ew_B", "da_spec"]].rename(
        columns={"ew_A": "ew_A_1", "ew_B": "ew_B_1", "da_spec": "da_1"}
    )
    lb = sol_B["lines_df"][["wave", "ion", "ew_A", "ew_B", "da_spec"]].rename(
        columns={"ew_A": "ew_A_2", "ew_B": "ew_B_2", "da_spec": "da_2"}
    )
    m = la.merge(lb, on=["wave", "ion"])
    r_val, p_val = stats.pearsonr(m["da_1"], m["da_2"]) if len(m) >= 5 else (np.nan, np.nan)
    rms_diff = float(np.std(m["da_1"] - m["da_2"], ddof=1)) if len(m) >= 3 else np.nan
    med_diff = float(np.median(m["da_1"] - m["da_2"])) if len(m) >= 3 else np.nan
    # Element-by-element chi2 between two elems_dict
    e1, e2 = sol_A["elems"], sol_B["elems"]
    common = sorted(set(e1) & set(e2))
    chi2_el = sum(
        ((e1[k]["dx_spec"] - e2[k]["dx_spec"]) ** 2) / (e1[k]["err"] ** 2 + e2[k]["err"] ** 2)
        for k in common
    )
    p_el = float(stats.chi2.sf(chi2_el, len(common))) if common else np.nan
    return {
        "pair": f"{name_A} vs {name_B}",
        "n_common_lines": int(len(m)),
        "r_lines": float(r_val),
        "p_lines": float(p_val),
        "rms_line_diff": rms_diff,
        "med_line_diff": med_diff,
        "n_common_elems": int(len(common)),
        "chi2_elems": float(chi2_el),
        "p_chi2_elems": p_el,
    }


def load_fits_header_meta(dp_id: str) -> dict:
    """Read wavelength coverage, spectral resolution, and header SNR directly from FITS header."""
    raw_bytes = sm.download_eso_fits(dp_id)
    hdr = fits.getheader(io.BytesIO(raw_bytes), 0)
    wmin = float(hdr["WAVELMIN"]) * 1e-9
    wmax = float(hdr["WAVELMAX"]) * 1e-9
    return {
        "em_min": wmin,
        "em_max": wmax,
        "em_res_power": float(hdr["SPEC_RES"]),
        "snr": float(hdr["SNR"]),
    }


def fetch_or_load_prior_surveys(refresh: bool = False) -> dict:
    """
    Load cached Gaia DR3 (GSP-Spec, GSP-Phot, FLAME, RAVE DR5) & ESO 116.28NN.001 archival
    metadata for TYC 6068-1392-1 / 1401-1 (cached in work/ so CLEAN_ROOM runs offline).
    """
    cache = WORK_DIR / "tyc6068_prior_surveys.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    q_gaia = """
    SELECT g.source_id, g.teff_gspphot, g.logg_gspphot, g.mh_gspphot,
           ap.teff_gspspec, ap.logg_gspspec, ap.mh_gspspec, ap.alphafe_gspspec,
           ap.mass_flame, ap.age_flame,
           rave.original_ext_source_id AS rave_obs_id, rave.clean_ravedr5_oid
    FROM gaiadr3.gaia_source AS g
    LEFT JOIN gaiadr3.astrophysical_parameters AS ap ON g.source_id = ap.source_id
    LEFT JOIN gaiadr3.ravedr5_best_neighbour AS rave ON g.source_id = rave.source_id
    WHERE g.source_id IN (5668676409117097984, 5668675653202854528)
    """
    rg = requests.post(
        "https://gea.esac.esa.int/tap-server/tap/sync",
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q_gaia},
        timeout=60,
    )
    rg.raise_for_status()
    df_g = pd.read_csv(io.StringIO(rg.text), dtype={"source_id": str, "rave_obs_id": str})
    q_eso = """
    SELECT proposal_id, target_name, instrument_name, snr, obs_release_date, dp_id
    FROM ivoa.ObsCore
    WHERE proposal_id LIKE '116.28NN%'
      AND s_ra BETWEEN 155.85 AND 155.98 AND s_dec BETWEEN -19.45 AND -19.34
    ORDER BY obs_release_date
    """
    re_eso = requests.post(
        "http://archive.eso.org/tap_obs/sync",
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q_eso},
        timeout=60,
    )
    re_eso.raise_for_status()
    df_p116 = pd.read_csv(io.StringIO(re_eso.text))
    dr3_dict = {}
    for row_g in df_g.itertuples(index=False):
        rd = row_g._asdict()
        sid_str = str(rd.pop("source_id")).strip()
        dr3_dict[sid_str] = {k: (None if pd.isna(v) else (str(v).strip() if k == "rave_obs_id" else int(v) if k == "clean_ravedr5_oid" else float(v))) for k, v in rd.items()}
    out = {
        "dr3": dr3_dict,
        "eso_p116": df_p116.to_dict("records"),
    }
    cache.write_text(json.dumps(out, indent=2))
    return out


def eval_bulk_earth_gof(ed: dict, teff_r: float = 6227.3, feh_base: float = 0.0) -> dict:
    """
    Evaluate McDonough (2003, Table 3) Bulk Earth engulfment goodness-of-fit chi2 and
    internal refractory (Tc > 1250 K) linearity vs constant offset.
    """
    els = sorted(ed.keys())
    dx = np.array([ed[e]["dx_spec"] for e in els])
    err = np.array([ed[e]["err"] for e in els])
    tc = np.array([ed[e]["tc"] for e in els])

    m_cz_e = dss.estimate_m_cz(teff_r, feh_base) * 332946.0487
    f_p = dss.compute_solar_mass_fractions(feh_base)
    valid = [i for i, e in enumerate(els) if e in dss.BULK_EARTH_MASS_FRAC and e in f_p]
    f_pv = np.array([f_p[els[i]] for i in valid])
    f_ev = np.array([dss.BULK_EARTH_MASS_FRAC[els[i]] for i in valid])
    dxv, errv = dx[valid], err[valid]

    w_v = 1.0 / (errv ** 2)
    c_flat = float(np.sum(w_v * dxv) / np.sum(w_v))
    chi2_flat = float(np.sum(((dxv - c_flat) / errv) ** 2))

    def obj_off(p):
        m_e, off = p
        if m_e < 0 or abs(off) > 0.5:
            return 1e12
        pred = off + np.log10(1.0 + (f_ev * m_e) / (f_pv * m_cz_e))
        return float(np.sum(((dxv - pred) / errv) ** 2))

    res_o = optimize.minimize(obj_off, [1.5, 0.0], method="Nelder-Mead")
    m_off, off_v = float(res_o.x[0]), float(res_o.x[1])
    pred_o = off_v + np.log10(1.0 + (f_ev * m_off) / (f_pv * m_cz_e))
    chi2_off = float(np.sum(((dxv - pred_o) / errv) ** 2))
    dof_off = int(len(valid) - 2)

    def obj_pure(m_e):
        if m_e < 0:
            return 1e12
        pred = np.log10(1.0 + (f_ev * m_e) / (f_pv * m_cz_e))
        return float(np.sum(((dxv - pred) / errv) ** 2))

    res_p = optimize.minimize_scalar(obj_pure, bounds=(0.0, 100.0), method="bounded")
    m_pure, chi2_pure = float(res_p.x), float(res_p.fun)
    dof_pure = int(len(valid) - 1)

    resids = sorted(
        [(els[valid[k]], float((dxv[k] - pred_o[k]) / errv[k])) for k in range(len(valid))],
        key=lambda x: abs(x[1]),
        reverse=True,
    )

    ref_m = tc > 1250.0
    sl_ref, esl_ref, _, chi2_ref_lin = dss.fit_wls_tc_slope(tc[ref_m], dx[ref_m], err[ref_m])
    w_r = 1.0 / (err[ref_m] ** 2)
    mu_r = float(np.sum(w_r * dx[ref_m]) / np.sum(w_r))
    chi2_ref_const = float(np.sum(((dx[ref_m] - mu_r) / err[ref_m]) ** 2))

    return {
        "n_be": int(len(valid)),
        "m_off": m_off,
        "off": off_v,
        "chi2_off": chi2_off,
        "dof_off": dof_off,
        "p_chi2_off": float(stats.chi2.sf(chi2_off, dof_off)),
        "chi2_flat": chi2_flat,
        "dchi2_off_vs_flat": chi2_flat - chi2_off,
        "m_pure": m_pure,
        "chi2_pure": chi2_pure,
        "dof_pure": dof_pure,
        "p_chi2_pure": float(stats.chi2.sf(chi2_pure, dof_pure)),
        "worst_resids": [[e, round(s, 2)] for e, s in resids[:8]],
        "n_ref_gt1250": int(np.sum(ref_m)),
        "ref_slope": float(sl_ref),
        "ref_slope_err": float(esl_ref),
        "chi2_ref_const": chi2_ref_const,
        "dof_ref_const": int(np.sum(ref_m) - 1),
        "chi2_ref_lin": float(chi2_ref_lin),
        "dof_ref_lin": int(np.sum(ref_m) - 2),
    }


def main() -> None:
    twins = pd.read_pickle(WORK_DIR / "eso_twins_vetted.pkl")
    eso = pd.read_pickle(WORK_DIR / "eso_obscore_all.pkl")
    eso_meta = eso.drop_duplicates("dp_id").set_index("dp_id")[["em_min", "em_max", "em_res_power", "snr"]].to_dict("index")
    for _, (dp1, dp2) in PUBLIC_ESPRESSO_EPOCHS.items():
        for dp in dp1 + dp2:
            if dp not in eso_meta:
                eso_meta[dp] = load_fits_header_meta(dp)

    curated = pd.read_csv(DATA_DIR / "curated_linelist.csv")
    curated = curated[curated["ion"].astype(int).isin(dsp.ATOM_DATA) & (curated["ion"].astype(int) != 19)].reset_index(drop=True)
    fe_ccf = curated[(curated["ion"].isin([26.0, 26.1, 22.0, 22.1, 24.0])) & (curated["wave"].between(3850.0, 8800.0))]
    mw = fe_ccf["wave"].to_numpy()
    mwt = np.ones(len(mw))

    row_esp = twins[(twins["pair_key"] == PAIR_KEY) & (twins["instrument"] == "ESPRESSO")].iloc[0].to_dict()
    row_fer = twins[(twins["pair_key"] == PAIR_KEY) & (twins["instrument"] == "FEROS")].iloc[0].to_dict()

    # 1. Run all public ESPRESSO epochs + 3-epoch coadd + FEROS
    print("=== 1. PUBLIC MULTI-EPOCH CONSISTENCY (114.27GE.001 + FEROS 0109.A-9001(A)) ===")
    epoch_rows = []
    epoch_sols = {}
    epoch_cleans = {}
    epoch_res = {}
    t1_dr4, g1_dr4, mh1_dr4 = float(row_esp["teff_use_1"]), float(row_esp["logg_dr4_1"]), float(row_esp["mh_dr4_1"])
    t2_dr4, g2_dr4, mh2_dr4 = float(row_esp["teff_use_2"]), float(row_esp["logg_dr4_2"]), float(row_esp["mh_dr4_2"])
    cal = pd.read_pickle(WORK_DIR / "calibration_models.pkl") if (WORK_DIR / "calibration_models.pkl").exists() else None

    for label, (dp1, dp2) in PUBLIC_ESPRESSO_EPOCHS.items():
        res, clean, spec1, spec2 = run_epoch_with_step3(row_esp, dp1, dp2, eso_meta, curated, mw, mwt)
        feh0 = float(np.median([mh1_dr4, mh2_dr4]))
        sol1 = dss.solve_pair_differential(clean, t1_dr4, g1_dr4, feh0, t2_dr4, g2_dr4, feh0)
        fe1_B = sol1["lines_df"].loc[sol1["lines_df"]["ion"] == 26.0, "a_B"]
        feh2_s = float(np.clip(float(fe1_B.median()) - 7.50, -1.5, 0.6))
        feh1_s = float(np.clip(feh2_s + sol1["fe1_dx"], -1.5, 0.6))
        t1_in = sol1["teff_A_spec"] if abs(sol1["dteff_corr"]) > 40.0 else t1_dr4
        g1_in = sol1["logg_A_spec"] if abs(sol1["dlogg_corr"]) > 0.05 else g1_dr4
        sol2 = dss.solve_pair_differential(clean, t1_in, g1_in, feh1_s, t2_dr4, g2_dr4, feh2_s)
        epoch_sols[label] = sol2
        epoch_cleans[label] = clean
        epoch_res[label] = res
        ed = res["elems_dict"]
        z_cn = z_cn_in = z_rw = z_dp = z_esp_hr = z_esp_own = np.nan
        if cal is not None:
            rc = m04.eval_gls_and_chi2(ed, *cal["tier_cn_models"]["HIGHRES"])
            rr = m04.eval_gls_and_chi2(ed, *cal["tier_raw_models"]["HIGHRES"])
            rd = m04.eval_gls_and_chi2(ed, *cal["tier_dop_models"]["HIGHRES"])
            re_own = m04.eval_gls_and_chi2(ed, *cal["esp_own_model"])
            z_cn = rc["z_gls"] / cal["vif_cn_std"]["HIGHRES"]
            z_cn_in = rc["z_gls"] / cal["vif_cn_std_in"]["HIGHRES"]
            z_rw = rr["z_gls"] / cal["vif_rw_std"]["HIGHRES"]
            z_dp = rd["z_gls"] / cal["vif_dop_std"]["HIGHRES"]
            z_esp_hr = rc["z_gls"] / cal["esp_subset"]["esp_under_hr_in_std"]
            z_esp_own = re_own["z_gls"] / cal["esp_subset"]["esp_own_vif_loo"]
        epoch_rows.append({
            "epoch": label,
            "hdr_snr1": float(np.nanmean([eso_meta[d]["snr"] for d in dp1])),
            "hdr_snr2": float(np.nanmean([eso_meta[d]["snr"] for d in dp2])),
            "n_lines": res["n_clean_lines"],
            "n_elems": res["n_elems"],
            "rv1": res["rv_1"],
            "rv2": res["rv_2"],
            "fwhm1": res["fwhm_1"],
            "fwhm2": res["fwhm_2"],
            "cont_snr1": res["cont_snr_1"],
            "cont_snr2": res["cont_snr_2"],
            "std_fe1": res["fe1_line_std"],
            "dteff_spec": res["dteff_spec_12"],
            "fe1_dx": res["fe1_dx_12"],
            "fe2_dx": res["fe2_dx_12"],
            "C_dx": ed["C"]["dx_spec"] if "C" in ed else np.nan,
            "O_dx": ed["O"]["dx_spec"] if "O" in ed else np.nan,
            "Na_dx": ed["Na"]["dx_spec"] if "Na" in ed else np.nan,
            "Al_dx": ed["Al"]["dx_spec"] if "Al" in ed else np.nan,
            "Ti_dx": ed["Ti"]["dx_spec"] if "Ti" in ed else np.nan,
            "Sc_dx": ed["Sc"]["dx_spec"] if "Sc" in ed else np.nan,
            "ref_minus_vol": res["ref_minus_vol_12"],
            "tc_slope": res["tc_slope_12"],
            "e_tc_slope": res["e_tc_slope_12"],
            "z_cn_std": z_cn,
            "z_cn_in": z_cn_in,
            "z_esp_hr": z_esp_hr,
            "z_esp_own": z_esp_own,
            "z_raw_std": z_rw,
            "z_dop_std": z_dp,
            "ew_li1": res["ew_li1"],
            "ew_li2": res["ew_li2"],
            "e_ew_li1": res["e_ew_li1"],
            "e_ew_li2": res["e_ew_li2"],
            "ali1": res["ali1"],
            "ali2": res["ali2"],
            "da_li": res["da_li_12"],
        })

    # FEROS run
    b1f = sm.coadd_star_spectra(list(row_fer["all_dps_1"]), "FEROS", mw, mwt, max_exp=10)
    b2f = sm.coadd_star_spectra(list(row_fer["all_dps_2"]), "FEROS", mw, mwt, max_exp=10)
    sf1, sf2 = m03.pick_best_overlap_band(b1f, b2f)
    clean_fer = m03.filter_clean_lines(sm.measure_twin_pair_lines(sf1, sf2, curated))
    sol_f1 = dss.solve_pair_differential(clean_fer, t1_dr4, g1_dr4, 0.05, t2_dr4, g2_dr4, 0.05)
    feh2_f = float(np.clip(float(sol_f1["lines_df"].loc[sol_f1["lines_df"]["ion"] == 26.0, "a_B"].median()) - 7.50, -1.5, 0.6))
    sol_f2 = dss.solve_pair_differential(
        clean_fer,
        sol_f1["teff_A_spec"] if abs(sol_f1["dteff_corr"]) > 40.0 else t1_dr4,
        sol_f1["logg_A_spec"] if abs(sol_f1["dlogg_corr"]) > 0.05 else g1_dr4,
        feh2_f + sol_f1["fe1_dx"],
        t2_dr4, g2_dr4, feh2_f,
    )
    res_fer = m03.analyze_one_pair(row_fer, eso_meta, curated, mw, mwt)
    ed_f = res_fer["elems_dict"]
    z_cn_f = z_cn_in_f = z_rw_f = z_dp_f = np.nan
    if cal is not None:
        rc_f = m04.eval_gls_and_chi2(ed_f, *cal["tier_cn_models"]["FEROS"])
        z_cn_f = rc_f["z_gls"] / cal["vif_cn_std"]["FEROS"]
        z_cn_in_f = rc_f["z_gls"] / cal["vif_cn_std_in"]["FEROS"]
        z_rw_f = m04.eval_gls_and_chi2(ed_f, *cal["tier_raw_models"]["FEROS"])["z_gls"] / cal["vif_rw_std"]["FEROS"]
        z_dp_f = m04.eval_gls_and_chi2(ed_f, *cal["tier_dop_models"]["FEROS"])["z_gls"] / cal["vif_dop_std"]["FEROS"]
    epoch_rows.append({
        "epoch": "FEROS 2022-05-09",
        "hdr_snr1": float(np.nanmean([eso_meta[d]["snr"] for d in row_fer["all_dps_1"]])),
        "hdr_snr2": float(np.nanmean([eso_meta[d]["snr"] for d in row_fer["all_dps_2"]])),
        "n_lines": res_fer["n_clean_lines"],
        "n_elems": res_fer["n_elems"],
        "rv1": res_fer["rv_1"],
        "rv2": res_fer["rv_2"],
        "fwhm1": res_fer["fwhm_1"],
        "fwhm2": res_fer["fwhm_2"],
        "cont_snr1": res_fer["cont_snr_1"],
        "cont_snr2": res_fer["cont_snr_2"],
        "std_fe1": res_fer["fe1_line_std"],
        "dteff_spec": res_fer["dteff_spec_12"],
        "fe1_dx": res_fer["fe1_dx_12"],
        "fe2_dx": res_fer["fe2_dx_12"],
        "C_dx": ed_f["C"]["dx_spec"] if "C" in ed_f else np.nan,
        "O_dx": ed_f["O"]["dx_spec"] if "O" in ed_f else np.nan,
        "Na_dx": ed_f["Na"]["dx_spec"] if "Na" in ed_f else np.nan,
        "Al_dx": ed_f["Al"]["dx_spec"] if "Al" in ed_f else np.nan,
        "Ti_dx": ed_f["Ti"]["dx_spec"] if "Ti" in ed_f else np.nan,
        "Sc_dx": ed_f["Sc"]["dx_spec"] if "Sc" in ed_f else np.nan,
        "ref_minus_vol": res_fer["ref_minus_vol_12"],
        "tc_slope": res_fer["tc_slope_12"],
        "e_tc_slope": res_fer["e_tc_slope_12"],
        "z_cn_std": z_cn_f,
        "z_cn_in": z_cn_in_f,
        "z_esp_hr": np.nan,
        "z_esp_own": np.nan,
        "z_raw_std": z_rw_f,
        "z_dop_std": z_dp_f,
        "ew_li1": res_fer["ew_li1"],
        "ew_li2": res_fer["ew_li2"],
        "e_ew_li1": res_fer["e_ew_li1"],
        "e_ew_li2": res_fer["e_ew_li2"],
        "ali1": res_fer["ali1"],
        "ali2": res_fer["ali2"],
        "da_li": res_fer["da_li_12"],
    })
    df_epochs = pd.DataFrame(epoch_rows)
    df_epochs.to_csv(WORK_DIR / "tyc6068_multiepoch.csv", index=False)
    print(df_epochs[["epoch", "n_lines", "n_elems", "fe1_dx", "fe2_dx", "C_dx", "O_dx", "Na_dx", "ref_minus_vol", "tc_slope", "z_cn_std", "z_cn_in", "z_esp_own", "z_dop_std", "da_li"]].to_string(index=False))
    pd.to_pickle(epoch_sols["3-Epoch Coadd (Feb-Mar25)"], WORK_DIR / "tyc6068_3ep_coadd_sol.pkl")

    # 2. Cross-epoch & Cross-instrument line-by-line correlation & chi2
    print("\n=== 2. LINE-BY-LINE & ELEMENT-BY-ELEMENT INTER-EPOCH / CROSS-INSTRUMENT TESTS ===")
    cmp_rows = [
        compare_two_runs_lines(epoch_cleans["2025-02-27 (SNR~41)"], epoch_sols["2025-02-27 (SNR~41)"],
                               epoch_cleans["2025-03-30 (SNR~59)"], epoch_sols["2025-03-30 (SNR~59)"],
                               "ESP 02-27", "ESP 03-30"),
        compare_two_runs_lines(epoch_cleans["2025-02-25 (SNR~20)"], epoch_sols["2025-02-25 (SNR~20)"],
                               epoch_cleans["2025-03-30 (SNR~59)"], epoch_sols["2025-03-30 (SNR~59)"],
                               "ESP 02-25", "ESP 03-30"),
        compare_two_runs_lines(epoch_cleans["2025-03-30 (SNR~59)"], epoch_sols["2025-03-30 (SNR~59)"],
                               clean_fer, sol_f2,
                               "ESP 03-30", "FEROS 22-05"),
        compare_two_runs_lines(epoch_cleans["3-Epoch Coadd (Feb-Mar25)"], epoch_sols["3-Epoch Coadd (Feb-Mar25)"],
                               clean_fer, sol_f2,
                               "ESP 3ep-Coadd", "FEROS 22-05"),
    ]
    df_cmp = pd.DataFrame(cmp_rows)
    df_cmp["err_scale_factor"] = np.sqrt(df_cmp["chi2_elems"] / df_cmp["n_common_elems"])
    df_cmp.to_csv(WORK_DIR / "tyc6068_epoch_comparisons.csv", index=False)
    print(df_cmp.to_string(index=False))

    # 3. Parameter, Wavelength-Detrend, Line-Subset, Veiling, & Diffusion Predictor Tests
    print("\n=== 3. PARAMETER & SYSTEMATICS SENSITIVITY GRID ===")
    clean_coadd = epoch_cleans["3-Epoch Coadd (Feb-Mar25)"]
    diag_stats = {}
    for tag_sp, clean_sp, sol_sp in [
        ("esp_0330", epoch_cleans["2025-03-30 (SNR~59)"], epoch_sols["2025-03-30 (SNR~59)"]),
        ("esp_3ep", clean_coadd, epoch_sols["3-Epoch Coadd (Feb-Mar25)"]),
    ]:
        ld = sol_sp["lines_df"]
        fe1 = ld[ld["ion"] == 26.0]
        r_wav, p_wav = stats.spearmanr(fe1["wave"], fe1["da_spec"])
        sl_wav, _, _, _, _ = stats.linregress(fe1["wave"] / 1000.0, fe1["da_spec"])
        r_ew, p_ew = stats.spearmanr(0.5 * (fe1["ew_A"] + fe1["ew_B"]), fe1["da_spec"])
        weak = fe1[0.5 * (fe1["ew_A"] + fe1["ew_B"]) < 30.0]
        strong = fe1[0.5 * (fe1["ew_A"] + fe1["ew_B"]) > 65.0]
        ew_rat_weak = float(np.median(weak["ew_A"] / weak["ew_B"])) if len(weak) else np.nan
        ew_rat_str = float(np.median(strong["ew_A"] / strong["ew_B"])) if len(strong) else np.nan
        depth_rat = float(np.median(fe1["depth_A"] / fe1["depth_B"]))
        sig_rat = float(np.median(fe1["sig_A"] / fe1["sig_B"]))

        ed = sol_sp["elems"]
        els = sorted(ed.keys())
        tcs = np.array([ed[e]["tc"] for e in els])
        dxs = np.array([ed[e]["dx_spec"] for e in els])
        errs = np.array([ed[e]["err"] for e in els])
        slope_0, es_0, _, _ = dss.fit_wls_tc_slope(tcs, dxs, errs)

        ld_dt = ld.copy()
        ld_dt["da_dt"] = ld_dt["da_spec"] - sl_wav * (ld_dt["wave"] - 5800.0) / 1000.0
        dx_dt = np.array([float(ld_dt[ld_dt["z"] == [k for k, v in dsp.ATOM_DATA.items() if v[0] == e][0]]["da_dt"].median()) for e in els])
        slope_dt, es_dt, _, _ = dss.fit_wls_tc_slope(tcs, dx_dt, errs)

        sub_mask = np.array([e not in ("C", "O") and e not in dss.S_PROCESS and e not in ("Sc", "Ba", "Sr", "Y", "Zr", "La", "Ce", "Nd") for e in els])
        slope_sub, es_sub, _, _ = dss.fit_wls_tc_slope(tcs[sub_mask], dxs[sub_mask], errs[sub_mask])

        z_arr = np.array([[k for k, v in dsp.ATOM_DATA.items() if v[0] == e][0] for e in els], dtype=float)
        chi1_arr = np.array([dsp.ATOM_DATA[int(z)][2] for z in z_arr])
        r_tc, p_tc = stats.spearmanr(tcs, dxs)
        r_z, p_z = stats.spearmanr(z_arr, dxs)
        r_chi, p_chi = stats.spearmanr(chi1_arr, dxs)

        be_gof = eval_bulk_earth_gof(ed, teff_r=t1_dr4, feh_base=0.0)
        diag_stats[tag_sp] = {
            "r_wav": float(r_wav), "p_wav": float(p_wav), "sl_wav": float(sl_wav),
            "r_ew": float(r_ew), "p_ew": float(p_ew),
            "ew_rat_weak": ew_rat_weak, "ew_rat_strong": ew_rat_str,
            "depth_rat": depth_rat, "sig_rat": sig_rat,
            "slope_base": float(slope_0), "e_slope_base": float(es_0),
            "slope_wav_detrend": float(slope_dt), "e_slope_wav_detrend": float(es_dt),
            "slope_no_co_s_sc": float(slope_sub), "e_slope_no_co_s_sc": float(es_sub),
            "r_tc": float(r_tc), "p_tc": float(p_tc),
            "r_z": float(r_z), "p_z": float(p_z),
            "r_chi1": float(r_chi), "p_chi1": float(p_chi),
            "bulk_earth_gof": be_gof,
        }
        print(
            f"  [{tag_sp}] BulkEarth GOF: M={be_gof['m_off']:.2f} Me, chi2={be_gof['chi2_off']:.1f}/{be_gof['dof_off']} (p={be_gof['p_chi2_off']:.2e}) | "
            f"Ref(>1250K) slope={be_gof['ref_slope']:+.3f}+-{be_gof['ref_slope_err']:.3f}, chi2_const={be_gof['chi2_ref_const']:.1f}/{be_gof['dof_ref_const']}"
        )

    grid_specs = [
        ("Gaia DR4 nominal (dTeff=+47K, dlogg=+0.04, mh=-0.025)", 6227.3, 4.409, 0.124, 6180.4, 4.373, -0.025, 0.0, 0.0),
        ("Matched Solar [Fe/H]=0.0, dTeff=+47K (Gaia)",           6227.3, 4.409, 0.000, 6180.4, 4.373, 0.000, 0.0, 0.0),
        ("dTeff = 0 K (exact twin T=6180, mh=0.0)",               6180.4, 4.373, 0.000, 6180.4, 4.373, 0.000, 0.0, 0.0),
        ("dTeff = -13 K (spec balance, mh=0.0)",                  6167.3, 4.413, 0.000, 6180.4, 4.373, 0.000, 0.0, 0.0),
        ("dTeff = -100 K perturb (mh=0.0)",                       6080.4, 4.373, 0.000, 6180.4, 4.373, 0.000, 0.0, 0.0),
        ("dTeff = +100 K perturb (mh=0.0)",                       6280.4, 4.373, 0.000, 6180.4, 4.373, 0.000, 0.0, 0.0),
        ("dlogg = +0.15 perturb (mh=0.0)",                        6227.3, 4.523, 0.000, 6180.4, 4.373, 0.000, 0.0, 0.0),
        ("dlogg = -0.15 perturb (mh=0.0)",                        6227.3, 4.223, 0.000, 6180.4, 4.373, 0.000, 0.0, 0.0),
        ("dvt = +0.15 km/s perturb (mh=0.0)",                     6227.3, 4.409, 0.000, 6180.4, 4.373, 0.000, 0.15, 0.0),
        ("Spec 2-pass balance (toy [Fe/H]_B=+0.34)",              6167.3, 4.413, 0.440, 6180.4, 4.373, 0.337, 0.0, 0.01),
    ]

    sens_rows = []
    for desc, t1, g1, f1, t2, g2, f2, dvt_p, _ in grid_specs:
        vt1 = dss.estimate_vt_emp(t1, g1) + dvt_p
        vt2 = dss.estimate_vt_emp(t2, g2)
        atmA = dsp.build_atmosphere(t1, g1, f1)
        atmB = dsp.build_atmosphere(t2, g2, f2)
        aA = np.array([dsp.invert_abund_for_ew(atmA, r.wave, r.z, r.ion_stage, r.chi_ev, r.loggf, r.ew_A, vt1, r.c6) for r in clean_coadd.itertuples()])
        aB = np.array([dsp.invert_abund_for_ew(atmB, r.wave, r.z, r.ion_stage, r.chi_ev, r.loggf, r.ew_B, vt2, r.c6) for r in clean_coadd.itertuples()])
        tmp = clean_coadd.copy()
        tmp["da"] = aA - aB
        fe1_d = float(tmp[tmp["ion"] == 26.0]["da"].median())
        fe2_d = float(tmp[tmp["ion"] == 26.1]["da"].median())
        els_d, dxs_d, errs_d, tcs_d = [], [], [], []
        ed_map = {}
        for zv, grp in tmp.groupby("z"):
            sym = dsp.ATOM_DATA[zv][0]
            if sym not in dss.TC_LODDERS03:
                continue
            vals = grp["da"].dropna().to_numpy()
            if len(vals) == 0:
                continue
            val = float(np.median(vals))
            err_v = max(float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) >= 3 else 0.020, 0.008)
            els_d.append(sym); dxs_d.append(val); errs_d.append(err_v); tcs_d.append(dss.TC_LODDERS03[sym])
            ed_map[sym] = val
        tcs_arr, dxs_arr, errs_arr = np.array(tcs_d), np.array(dxs_d), np.array(errs_d)
        sl, esl, _, _ = dss.fit_wls_tc_slope(tcs_arr, dxs_arr, errs_arr)
        m_p, _, _, m_o, _ = dss.fit_engulfed_mass(els_d, dxs_arr, errs_arr, t1, f2)
        pred_li = dss.predict_li_excess(m_o if m_o > 0.1 else m_p, dss.estimate_m_cz(t1, f1), 2.95, li_ppm=1.1)
        sens_rows.append({
            "case": desc,
            "fe1": fe1_d,
            "fe2": fe2_d,
            "fe1_minus_fe2": fe1_d - fe2_d,
            "C": ed_map.get("C", np.nan),
            "O": ed_map.get("O", np.nan),
            "Al": ed_map.get("Al", np.nan),
            "tc_slope": sl,
            "m_eng_off": m_o,
            "pred_dli_bulk_earth": pred_li,
        })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(WORK_DIR / "tyc6068_sensitivity_grid.csv", index=False)
    print(df_sens.to_string(index=False))

    # 4. Calibrated M_eng & Bulk Earth (1.1 ppm) Li grid
    print("\n=== 4. CALIBRATED M_ENG & BULK EARTH (1.1 ppm) LITHIUM EXCESS GRID ===")
    m_rows = []
    for ds_name, sol_x in [("ESP 03-30", epoch_sols["2025-03-30 (SNR~59)"]), ("ESP 3ep-Coadd", epoch_sols["3-Epoch Coadd (Feb-Mar25)"])]:
        ed = sol_x["elems"]
        els = sorted(ed.keys())
        dxs = np.array([ed[e]["dx_spec"] for e in els])
        errs = np.array([ed[e]["err"] for e in els])
        for teff_use in [6167.3, 6180.4, 6227.3]:
            for feh_base in [-0.025, 0.000, 0.050, 0.337]:
                m_cz = dss.estimate_m_cz(teff_use, feh_base)
                m_p, _, _, m_o, dc_o = dss.fit_engulfed_mass(els, dxs, errs, teff_use, feh_base)
                m_use = m_o if m_o > 0.1 else m_p
                dli_be = dss.predict_li_excess(m_use, m_cz, 2.95, li_ppm=1.1)
                dli_bse = dss.predict_li_excess(m_use, m_cz, 2.95, li_ppm=1.6)
                m_rows.append({
                    "dataset": ds_name, "teff": teff_use, "feh_base": feh_base,
                    "m_cz_earth": m_cz * 332946.0487,
                    "m_pure": m_p, "m_off": m_o, "dchi2_off": dc_o,
                    "pred_dli_bulk_earth_1p1": dli_be, "pred_dli_bse_1p6": dli_bse,
                })
    df_m = pd.DataFrame(m_rows)
    df_m.to_csv(WORK_DIR / "tyc6068_mass_grid.csv", index=False)
    print(df_m.to_string(index=False))

    # 5. Li Delta-Teff systematic audit (matched separately on 03-30 and 3-epoch co-add; zero mixed baselines!)
    r0330 = df_epochs[df_epochs["epoch"].str.contains("2025-03-30")].iloc[0]
    r3ep = df_epochs[df_epochs["epoch"].str.contains("3-Epoch")].iloc[0]
    rfer = df_epochs[df_epochs["epoch"].str.contains("FEROS")].iloc[0]
    atm2_li = dsp.build_atmosphere(t2_dr4, g2_dr4, 0.0)
    vt2_0 = dss.estimate_vt_emp(t2_dr4, g2_dr4)

    def _li_sens_for_epoch(ew1_v: float, ew2_v: float) -> dict[str, float]:
        a2_v = dss.invert_li_doublet_ew(atm2_li, ew2_v, vt2_0)
        out_d = {}
        for dt in [-50.0, -30.0, -13.0, 0.0, 30.0, 47.0, 50.0]:
            atm1_v = dsp.build_atmosphere(t2_dr4 + dt, g1_dr4, 0.08)
            a1_v = dss.invert_li_doublet_ew(atm1_v, ew1_v, dss.estimate_vt_emp(t2_dr4 + dt, g1_dr4))
            out_d[str(int(dt))] = float(a1_v - a2_v)
        return out_d

    li_teff_sens_0330 = _li_sens_for_epoch(float(r0330["ew_li1"]), float(r0330["ew_li2"]))
    li_teff_sens_3ep = _li_sens_for_epoch(float(r3ep["ew_li1"]), float(r3ep["ew_li2"]))

    # Exact EW-only dex uncertainty (holding atmosphere fixed!)
    atm1_0 = dsp.build_atmosphere(float(t2_dr4 + r0330["dteff_spec"]), g1_dr4, 0.08)
    vt1_0 = dss.estimate_vt_emp(float(t2_dr4 + r0330["dteff_spec"]), g1_dr4)
    a1_base = dss.invert_li_doublet_ew(atm1_0, float(r0330["ew_li1"]), vt1_0)
    a2_base = dss.invert_li_doublet_ew(atm2_li, float(r0330["ew_li2"]), vt2_0)
    dli_ew1 = abs(dss.invert_li_doublet_ew(atm1_0, float(r0330["ew_li1"] + r0330["e_ew_li1"]), vt1_0) - a1_base)
    dli_ew2 = abs(dss.invert_li_doublet_ew(atm2_li, float(r0330["ew_li2"] + r0330["e_ew_li2"]), vt2_0) - a2_base)
    sig_ew_only = float(np.hypot(dli_ew1, dli_ew2))

    # Co-add EW uncertainty
    sol3_dt = float(epoch_sols["3-Epoch Coadd (Feb-Mar25)"]["dteff_spec"])
    atm1_3 = dsp.build_atmosphere(float(t2_dr4 + sol3_dt), g1_dr4, 0.08)
    vt1_3 = dss.estimate_vt_emp(float(t2_dr4 + sol3_dt), g1_dr4)
    a1_b3 = dss.invert_li_doublet_ew(atm1_3, float(r3ep["ew_li1"]), vt1_3)
    dli_ew1_3 = abs(dss.invert_li_doublet_ew(atm1_3, float(r3ep["ew_li1"] + r3ep["e_ew_li1"]), vt1_3) - a1_b3)
    dli_ew2_3 = abs(dss.invert_li_doublet_ew(atm2_li, float(r3ep["ew_li2"] + r3ep["e_ew_li2"]), vt2_0) - dss.invert_li_doublet_ew(atm2_li, float(r3ep["ew_li2"]), vt2_0))
    sig_ew_only_3ep = float(np.hypot(dli_ew1_3, dli_ew2_3))

    sig_teff_50 = 0.5 * abs(li_teff_sens_0330["50"] - li_teff_sens_0330["-50"])
    sig_teff_30 = 0.5 * abs(li_teff_sens_0330["30"] - li_teff_sens_0330["-30"])
    sig_tot_50 = float(np.hypot(sig_ew_only, sig_teff_50))
    sig_tot_30 = float(np.hypot(sig_ew_only, sig_teff_30))
    sig_tot_50_3ep = float(np.hypot(sig_ew_only_3ep, sig_teff_50))
    sig_tot_30_3ep = float(np.hypot(sig_ew_only_3ep, sig_teff_30))

    cal_m = df_m[(df_m["feh_base"].between(-0.03, 0.06)) & (df_m["teff"].between(6160.0, 6235.0))]
    dli_pred_lo = float(cal_m["pred_dli_bulk_earth_1p1"].min())
    dli_pred_hi = float(cal_m["pred_dli_bulk_earth_1p1"].max())
    fer_vs_esp_li2_sig = float(abs(rfer["ew_li2"] - r0330["ew_li2"]) / np.hypot(rfer["e_ew_li2"], r0330["e_ew_li2"]))

    # 5. Read ESPRESSO DRS CCF headers & FEROS header metadata directly from FITS files
    print("\n=== 5. DRS CCF & LINE WIDTH DIAGNOSTIC (FROM FITS HEADERS) ===")
    drs_epochs = {}
    for ep_lbl, (dp1, dp2) in PUBLIC_ESPRESSO_EPOCHS.items():
        if "Coadd" in ep_lbl:
            continue
        h1 = fits.getheader(io.BytesIO(sm.download_eso_fits(dp1[0])), 0)
        h2 = fits.getheader(io.BytesIO(sm.download_eso_fits(dp2[0])), 0)
        drs_epochs[ep_lbl] = {
            "rv1": float(h1["ESO QC CCF RV"]),
            "rv2": float(h2["ESO QC CCF RV"]),
            "fwhm1": float(h1["ESO QC CCF FWHM"]),
            "fwhm2": float(h2["ESO QC CCF FWHM"]),
            "contrast1": float(h1["ESO QC CCF CONTRAST"]),
            "contrast2": float(h2["ESO QC CCF CONTRAST"]),
            "snr1": float(h1["SNR"]),
            "snr2": float(h2["SNR"]),
            "exptime1": float(h1["EXPTIME"]),
            "exptime2": float(h2["EXPTIME"]),
        }
    hf1 = fits.getheader(io.BytesIO(sm.download_eso_fits(list(row_fer["all_dps_1"])[0])), 0)
    hf2 = fits.getheader(io.BytesIO(sm.download_eso_fits(list(row_fer["all_dps_2"])[0])), 0)
    drs_epochs["FEROS"] = {
        "snr1": float(hf1["SNR"]),
        "snr2": float(hf2["SNR"]),
        "exptime1": float(hf1["EXPTIME"]),
        "exptime2": float(hf2["EXPTIME"]),
    }

    drs_0330 = drs_epochs["2025-03-30 (SNR~59)"]
    fwhm_inst = 299792.458 / float(eso_meta[PUBLIC_ESPRESSO_EPOCHS["2025-03-30 (SNR~59)"][0][0]]["em_res_power"])
    vsini_est = {}
    for star_lbl, fw_ccf in [("rich", drs_0330["fwhm1"]), ("poor", drs_0330["fwhm2"])]:
        vals_v = []
        for vmac in [4.5, 5.0]:
            rem2 = max(fw_ccf**2 - fwhm_inst**2 - vmac**2, 0.0)
            vals_v.append(float(np.sqrt(rem2) / 1.8))
        vsini_est[star_lbl] = vals_v
        print(f"  {star_lbl}: DRS FWHM={fw_ccf:.2f} km/s -> v sin i ~ {min(vals_v):.1f}-{max(vals_v):.1f} km/s")

    prior_surveys = fetch_or_load_prior_surveys(refresh=False)
    audit_summary = {
        "row_esp_dr4": {k: (None if pd.isna(v) else float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else bool(v) if isinstance(v, (np.bool_, bool)) else str(v))
                        for k, v in row_esp.items() if k not in ("all_dps_1", "all_dps_2")},
        "drs_headers": drs_epochs,
        "diag_stats": diag_stats,
        "li_audit": {
            "li_teff_sens_0330": li_teff_sens_0330,
            "li_teff_sens_3ep": li_teff_sens_3ep,
            "sig_ew_only": sig_ew_only,
            "sig_ew_only_3ep": sig_ew_only_3ep,
            "sig_teff_50": float(sig_teff_50),
            "sig_teff_30": float(sig_teff_30),
            "sig_tot_50": sig_tot_50,
            "sig_tot_30": sig_tot_30,
            "sig_tot_50_3ep": sig_tot_50_3ep,
            "sig_tot_30_3ep": sig_tot_30_3ep,
            "pred_dli_be_min": dli_pred_lo,
            "pred_dli_be_max": dli_pred_hi,
            "tension_sig_50k_range": [
                float((dli_pred_lo - float(r0330["da_li"])) / sig_tot_50),
                float((dli_pred_hi - float(r0330["da_li"])) / sig_tot_50),
            ],
            "tension_sig_30k_range": [
                float((dli_pred_lo - float(r0330["da_li"])) / sig_tot_30),
                float((dli_pred_hi - float(r0330["da_li"])) / sig_tot_30),
            ],
            "tension_sig_50k_3ep_range": [
                float((dli_pred_lo - float(r3ep["da_li"])) / sig_tot_50_3ep),
                float((dli_pred_hi - float(r3ep["da_li"])) / sig_tot_50_3ep),
            ],
            "tension_sig_30k_3ep_range": [
                float((dli_pred_lo - float(r3ep["da_li"])) / sig_tot_30_3ep),
                float((dli_pred_hi - float(r3ep["da_li"])) / sig_tot_30_3ep),
            ],
            "tension_sig_gaia_dt47_0330_range": [
                float((dli_pred_lo - li_teff_sens_0330["47"]) / sig_tot_50),
                float((dli_pred_hi - li_teff_sens_0330["47"]) / sig_tot_50),
            ],
            "tension_sig_gaia_dt47_3ep_range": [
                float((dli_pred_lo - li_teff_sens_3ep["47"]) / sig_tot_50_3ep),
                float((dli_pred_hi - li_teff_sens_3ep["47"]) / sig_tot_50_3ep),
            ],
            "feros_vs_esp_li2_sigma": fer_vs_esp_li2_sig,
        },
        "vsini_est": vsini_est,
        "prior_surveys": prior_surveys,
    }
    (WORK_DIR / "tyc6068_audit_summary.json").write_text(json.dumps(audit_summary, indent=2))
    print(
        f"Li Audit (Bulk Earth 1.1 ppm): EW_err={sig_ew_only:.3f} dex, Teff(+-50K)={sig_teff_50:.3f} dex -> sig_tot={sig_tot_50:.3f} dex; "
        f"tension={audit_summary['li_audit']['tension_sig_50k_range'][0]:.1f}-{audit_summary['li_audit']['tension_sig_50k_range'][1]:.1f}sigma (+-50K) | "
        f"FEROS vs ESP Star 2 Li={fer_vs_esp_li2_sig:.2f}sigma"
    )


if __name__ == "__main__":
    main()
