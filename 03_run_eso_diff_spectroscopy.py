#!/usr/bin/env python3
"""
Step 3: Download ESO Phase 3 1D reduced spectra for all vetted Gaia DR4 twin pairs
and literature controls, perform CCF RV alignment & exposure co-addition, twin-
synchronized local continuum normalization, clean unblended line-by-line differential
EW/Voigt CoG + Fe I/Fe II excitation-ionization balance, plus Li I 6707.8 A doublet
and UVES-Blue Be II 3131.07 A diagnostics.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
import pathlib
import time
import numpy as np
import pandas as pd

import diff_spec_physics as dsp
import spec_measure as sm
import diff_spec_solver as dss

WORK_DIR = pathlib.Path("work")
DATA_DIR = pathlib.Path("data")

TELLURIC_MASKS = [
    (6276.0, 6292.0),
    (6866.0, 6948.0),
    (7164.0, 7335.0),
    (7592.0, 7690.0),
]


def is_telluric_masked(wave: np.ndarray) -> np.ndarray:
    bad = np.zeros(len(wave), dtype=bool)
    for w0, w1 in TELLURIC_MASKS:
        bad |= (wave >= w0) & (wave <= w1)
    return bad


def select_matched_dps(
    dps1: list[str],
    dps2: list[str],
    eso_idx: pd.DataFrame,
    instrument: str,
    max_exp: int = 10,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """
    Pick highest-SNR resolution- & wavelength-matched exposures for Star 1 and Star 2:
      Returns (opt_dps1, opt_dps2, blue_dps1, blue_dps2)
    where blue_dps cover UVES Be II 3131 A (<3300 A) if BOTH stars have blue spectra.
    """
    s1 = eso_idx.reindex(dps1).dropna(subset=["em_min", "em_max"]).copy()
    s2 = eso_idx.reindex(dps2).dropna(subset=["em_min", "em_max"]).copy()
    if len(s1) == 0 or len(s2) == 0:
        return dps1[:max_exp], dps2[:max_exp], [], []

    for df in (s1, s2):
        df["w0"] = df["em_min"].astype(float) * 1e10
        df["w1"] = df["em_max"].astype(float) * 1e10
        df["res"] = df["em_res_power"].astype(float)
        df["snr"] = df["snr"].astype(float)

    # UVES-Blue check covering 3120-3145 A
    blue1, blue2 = [], []
    if instrument == "UVES":
        b1 = s1[(s1["w0"] <= 3120.0) & (s1["w1"] >= 3250.0)].sort_values("snr", ascending=False)
        b2 = s2[(s2["w0"] <= 3120.0) & (s2["w1"] >= 3250.0)].sort_values("snr", ascending=False)
        if len(b1) > 0 and len(b2) > 0:
            r_b1 = float(b1.iloc[0]["res"])
            r_b2 = float(b2.iloc[0]["res"])
            if abs(r_b1 - r_b2) / max(r_b1, r_b2, 1.0) <= 0.35:
                blue1 = list(b1.index[:8])
                blue2 = list(b2.index[:8])

    # Optical band matching (prefer widest coverage inside 4500-7900 A with matched R & high SNR)
    o1 = s1[s1["w1"] >= 5600.0].copy()
    o2 = s2[s2["w1"] >= 5600.0].copy()
    if len(o1) == 0 or len(o2) == 0:
        o1, o2 = s1, s2

    # Score candidate (band1, band2) settings grouped by rounded (w0, w1, res)
    for df in (o1, o2):
        df["mode"] = [
            (round(r.w0 / 80.0) * 80, round(r.w1 / 80.0) * 80, round(r.res / 10000.0) * 10000)
            for r in df.itertuples()
        ]

    best_score = -1.0
    best_m1, best_m2 = None, None
    g1 = o1.groupby("mode")
    g2 = o2.groupby("mode")
    for m1, df1 in g1:
        w0_1, w1_1, r_1 = m1
        for m2, df2 in g2:
            w0_2, w1_2, r_2 = m2
            ov = min(w1_1, w1_2) - max(w0_1, w0_2)
            opt_ov = min(min(w1_1, w1_2), 6850.0) - max(max(w0_1, w0_2), 4700.0)
            if ov < 800.0:
                continue
            r_diff = abs(r_1 - r_2) / max(r_1, r_2, 1.0)
            if r_diff > 0.32 and instrument in ("UVES", "ESPRESSO"):
                continue
            snr_min = min(float(df1["snr"].max()), float(df2["snr"].max()))
            score = (max(opt_ov, 0.0) + 0.35 * ov) * min(snr_min, 250.0) * (1.0 - 0.5 * r_diff)
            if score > best_score:
                best_score = score
                best_m1, best_m2 = m1, m2

    if best_m1 is None:
        return list(o1.sort_values("snr", ascending=False).index[:max_exp]), list(o2.sort_values("snr", ascending=False).index[:max_exp]), blue1, blue2

    sel1 = list(o1[o1["mode"] == best_m1].sort_values("snr", ascending=False).index[:max_exp])
    sel2 = list(o2[o2["mode"] == best_m2].sort_values("snr", ascending=False).index[:max_exp])
    return sel1, sel2, blue1, blue2


def pick_best_overlap_band(bands1: list[dict], bands2: list[dict]) -> tuple[dict, dict] | None:
    best = None
    best_ov = 0.0
    for s1 in bands1:
        for s2 in bands2:
            ov = min(float(s1["wave_rest"][-1]), float(s2["wave_rest"][-1])) - max(float(s1["wave_rest"][0]), float(s2["wave_rest"][0]))
            if ov > best_ov:
                best_ov = ov
                best = (s1, s2)
    return best if best_ov > 400.0 else None


def filter_clean_lines(raw_df: pd.DataFrame) -> pd.DataFrame:
    if len(raw_df) == 0:
        return raw_df
    df = raw_df.copy()
    c_kms = sm.C_KMS
    df["sig_mean"] = 0.5 * (df["sig_A"] + df["sig_B"])
    df["sig_kms"] = c_kms * df["sig_mean"] / df["wave"]
    df["sig_kms_A"] = c_kms * df["sig_A"] / df["wave"]
    df["sig_kms_B"] = c_kms * df["sig_B"] / df["wave"]
    df["sig_diff"] = np.abs(df["sig_A"] - df["sig_B"]) / np.maximum(df["sig_A"], df["sig_B"])
    df["max_fit_rms"] = np.maximum(df["fit_rms_A"], df["fit_rms_B"])
    df["dir_diff_A"] = np.abs(df["ew_A"] - df["ew_A_dir"]) / np.maximum(df["ew_A"], 3.0)
    df["dir_diff_B"] = np.abs(df["ew_B"] - df["ew_B_dir"]) / np.maximum(df["ew_B"], 3.0)
    df["ew_min"] = np.minimum(df["ew_A"], df["ew_B"])
    df["ew_max"] = np.maximum(df["ew_A"], df["ew_B"])
    df["rel_dex_err"] = np.hypot(
        df["e_ew_A"] / np.maximum(df["ew_A"], 1.5),
        df["e_ew_B"] / np.maximum(df["ew_B"], 1.5),
    ) / np.log(10.0)

    fe_ref = df[(df["ion"] == 26.0) & (df["ew_min"] >= 8.0) & (df["ew_max"] <= 90.0) & (df["max_fit_rms"] < 0.03)]
    med_sig_kms = float(fe_ref["sig_kms"].median()) if len(fe_ref) >= 8 else float(df["sig_kms"].median())
    med_rms = float(fe_ref["max_fit_rms"].median()) if len(fe_ref) >= 8 else float(df["max_fit_rms"].median())
    rms_cap = max(0.022, min(0.055, 2.0 * med_rms))

    tell = is_telluric_masked(df["wave"].to_numpy())
    # Light elements (C, N, O, Na, Mg, Al, Si, S; z <= 16) have up to ~1.7-2.0x broader thermal/multiplet widths
    # than Fe I in narrow-line HARPS/ESPRESSO solar twins!
    is_light = df["z"] <= 16
    hi_sig_mult = np.where(is_light, 2.05, 1.55)
    keep = (
        (~tell)
        & (df["sig_kms_A"] >= 0.58 * med_sig_kms)
        & (df["sig_kms_A"] <= hi_sig_mult * med_sig_kms)
        & (df["sig_kms_B"] >= 0.58 * med_sig_kms)
        & (df["sig_kms_B"] <= hi_sig_mult * med_sig_kms)
        & (df["sig_diff"] <= 0.26)
        & (df["max_fit_rms"] <= rms_cap)
        & (df["dir_diff_A"] <= 0.20)
        & (df["dir_diff_B"] <= 0.20)
        & (df["ew_min"] >= 2.0)
        & (df["ew_max"] <= 135.0)
        & (df["rel_dex_err"] <= 0.22)
    )
    out = df[keep].copy().reset_index(drop=True)
    out.attrs["med_sig_kms"] = med_sig_kms
    out.attrs["rms_cap"] = rms_cap
    return out


def analyze_one_pair(row_d: dict, eso_meta: dict, curated: pd.DataFrame, mask_waves: np.ndarray, mask_weights: np.ndarray) -> dict | None:
    inst = str(row_d["instrument"])
    pkey = str(row_d["pair_key"])
    dps1 = list(row_d["all_dps_1"])
    dps2 = list(row_d["all_dps_2"])
    sub_ids = sorted(set(dps1 + dps2))
    eso_sub = pd.DataFrame.from_dict({k: eso_meta[k] for k in sub_ids if k in eso_meta}, orient="index")
    sel1, sel2, blue1, blue2 = select_matched_dps(dps1, dps2, eso_sub, inst, max_exp=10)

    # Prefetch FITS in small thread pool for speed
    all_need = sorted(set(sel1 + sel2 + blue1 + blue2))
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(sm.download_eso_fits, all_need))

    bands1 = sm.coadd_star_spectra(sel1, inst, mask_waves, mask_weights, max_exp=10)
    bands2 = sm.coadd_star_spectra(sel2, inst, mask_waves, mask_weights, max_exp=10)
    if not bands1 or not bands2:
        return {"pair_key": pkey, "instrument": inst, "status": "ccf_fail"}

    pair_opt = pick_best_overlap_band(bands1, bands2)
    if pair_opt is None:
        return {"pair_key": pkey, "instrument": inst, "status": "no_band_overlap"}
    spec1, spec2 = pair_opt

    # Measure line-by-line EWs (A = Star 1, B = Star 2 -> all dx = Star 1 - Star 2!)
    raw_lines = sm.measure_twin_pair_lines(spec1, spec2, curated)
    clean_lines = filter_clean_lines(raw_lines)
    if len(clean_lines) < 25:
        return {"pair_key": pkey, "instrument": inst, "status": f"few_lines({len(clean_lines)})"}

    t1 = float(row_d["teff_use_1"]) if np.isfinite(row_d.get("teff_use_1", np.nan)) else np.nan
    t2 = float(row_d["teff_use_2"]) if np.isfinite(row_d.get("teff_use_2", np.nan)) else np.nan
    if not np.isfinite(t1) and np.isfinite(t2):
        t1 = t2
    elif not np.isfinite(t2) and np.isfinite(t1):
        t2 = t1
    elif not np.isfinite(t1) and not np.isfinite(t2):
        t1 = t2 = 5800.0
    g1 = float(row_d["logg_dr4_1"]) if np.isfinite(row_d.get("logg_dr4_1", np.nan)) else 4.40
    g2 = float(row_d["logg_dr4_2"]) if np.isfinite(row_d.get("logg_dr4_2", np.nan)) else 4.40
    mh1 = float(row_d["mh_dr4_1"]) if np.isfinite(row_d.get("mh_dr4_1", np.nan)) else np.nan
    mh2 = float(row_d["mh_dr4_2"]) if np.isfinite(row_d.get("mh_dr4_2", np.nan)) else np.nan
    feh0 = float(np.nanmedian([mh1, mh2])) if np.any(np.isfinite([mh1, mh2])) else 0.0
    feh0 = float(np.clip(feh0, -1.5, 0.6))

    # Pass 1 -> refine baseline [Fe/H]_2 and large Teff/logg offset -> Pass 2 exact solve
    sol1 = dss.solve_pair_differential(clean_lines, t1, g1, feh0, t2, g2, feh0)
    fe1_B = sol1["lines_df"].loc[sol1["lines_df"]["ion"] == 26.0, "a_B"]
    feh2_spec = float(np.clip(float(fe1_B.median()) - 7.50, -1.5, 0.6)) if len(fe1_B) >= 5 else feh0
    feh1_spec = float(np.clip(feh2_spec + sol1["fe1_dx"], -1.5, 0.6)) if np.isfinite(sol1["fe1_dx"]) else feh0
    t1_in = sol1["teff_A_spec"] if abs(sol1["dteff_corr"]) > 40.0 else t1
    g1_in = sol1["logg_A_spec"] if abs(sol1["dlogg_corr"]) > 0.05 else g1
    sol = dss.solve_pair_differential(clean_lines, t1_in, g1_in, feh1_spec, t2, g2, feh2_spec)

    # Gather element summary (signed Star 1 - Star 2)
    elems = sol["elems"]
    if len(elems) < 8:
        return {"pair_key": pkey, "instrument": inst, "status": f"few_elems({len(elems)})"}

    e_names = sorted(elems.keys())
    dx_s = np.array([elems[e]["dx_spec"] for e in e_names])
    dx_g = np.array([elems[e]["dx_gaia"] for e in e_names])
    err_s = np.array([elems[e]["err"] for e in e_names])
    tcs = np.array([elems[e]["tc"] for e in e_names])

    slope_12, e_slope_12, int_12, chi2_12 = dss.fit_wls_tc_slope(tcs, dx_s, err_s)
    slope_g, e_slope_g, _, _ = dss.fit_wls_tc_slope(tcs, dx_g, err_s)

    # Check both orientations (Star 1 rich vs Star 2 rich) for physical engulfment mass
    m1, em1, dc1, mo1, dco1 = dss.fit_engulfed_mass(e_names, dx_s, err_s, t1, feh2_spec)
    m2, em2, dc2, mo2, dco2 = dss.fit_engulfed_mass(e_names, -dx_s, err_s, t2, feh1_spec)
    if (dc1 if np.isfinite(dc1) else -1.0) >= (dc2 if np.isfinite(dc2) else -1.0):
        rich_idx = 1
        m_earth, e_m_earth, dchi2_mass, m_off, dchi2_off = m1, em1, dc1, mo1, dco1
    else:
        rich_idx = 2
        m_earth, e_m_earth, dchi2_mass, m_off, dchi2_off = m2, em2, dc2, mo2, dco2

    # Refractory (> 1300 K, excl s-proc) vs Volatile (< 1050 K)
    vol_idx = [i for i, e in enumerate(e_names) if tcs[i] < 1050.0]
    ref_idx = [i for i, e in enumerate(e_names) if (tcs[i] >= 1300.0 and e not in dss.S_PROCESS)]
    sproc_idx = [i for i, e in enumerate(e_names) if e in dss.S_PROCESS]

    def wmean(idxs):
        if not idxs:
            return np.nan, np.nan
        w = 1.0 / (err_s[idxs] ** 2)
        return float(np.sum(w * dx_s[idxs]) / np.sum(w)), float(1.0 / np.sqrt(np.sum(w)))

    vol_dx, vol_err = wmean(vol_idx)
    ref_dx, ref_err = wmean(ref_idx)
    sp_dx, sp_err = wmean(sproc_idx)
    ref_minus_vol = float(ref_dx - vol_dx) if (np.isfinite(ref_dx) and np.isfinite(vol_dx)) else np.nan
    ref_minus_vol_err = float(np.hypot(ref_err, vol_err)) if np.isfinite(ref_minus_vol) else np.nan

    # Jackknife sensitivity: Leave-one-out min |z_slope|, drop C/O, drop s-process
    loo_zs = []
    for k in range(len(e_names)):
        m_k = np.arange(len(e_names)) != k
        if np.ptp(tcs[m_k]) < 200.0:
            continue
        sk, ek, _, _ = dss.fit_wls_tc_slope(tcs[m_k], dx_s[m_k], err_s[m_k])
        loo_zs.append(sk / max(ek, 1e-6))
    z_slope_12 = slope_12 / max(e_slope_12, 1e-6)
    z_loo_min = float(min(loo_zs, key=lambda v: abs(v))) if loo_zs else np.nan

    m_noco = np.array([e not in ("C", "O") for e in e_names])
    if np.sum(m_noco) >= 6 and np.ptp(tcs[m_noco]) > 200.0:
        sn, en, _, _ = dss.fit_wls_tc_slope(tcs[m_noco], dx_s[m_noco], err_s[m_noco])
        z_noco = sn / max(en, 1e-6)
    else:
        z_noco = np.nan

    # Li I 6707.8 A doublet
    li_res = sm.measure_li_doublet_pair(spec1, spec2)
    atm1 = dsp.build_atmosphere(sol["teff_A_spec"], sol["logg_A_spec"], feh1_spec)
    atm2 = dsp.build_atmosphere(t2, g2, feh2_spec)
    vt1 = sol["vt_A_spec"]
    vt2 = dss.estimate_vt_emp(t2, g2)
    ali1, ali2, ali1_lim, ali2_lim, da_li = np.nan, np.nan, np.nan, np.nan, np.nan
    ew_li1, ew_li2, e_ew_li1, e_ew_li2 = np.nan, np.nan, np.nan, np.nan
    pred_dli = np.nan
    if li_res is not None:
        ew_li1, ew_li2 = li_res["ew_li_A"], li_res["ew_li_B"]
        e_ew_li1, e_ew_li2 = li_res["e_ew_li_A"], li_res["e_ew_li_B"]
        ali1 = dss.invert_li_doublet_ew(atm1, ew_li1, vt1) if ew_li1 >= max(3.0 * e_ew_li1, 2.5) else np.nan
        ali2 = dss.invert_li_doublet_ew(atm2, ew_li2, vt2) if ew_li2 >= max(3.0 * e_ew_li2, 2.5) else np.nan
        ali1_lim = ali1 if np.isfinite(ali1) else dss.invert_li_doublet_ew(atm1, max(ew_li1, 0.0) + 3.0 * e_ew_li1, vt1)
        ali2_lim = ali2 if np.isfinite(ali2) else dss.invert_li_doublet_ew(atm2, max(ew_li2, 0.0) + 3.0 * e_ew_li2, vt2)
        if np.isfinite(ali1) and np.isfinite(ali2):
            da_li = float(ali1 - ali2)
        elif np.isfinite(ali1) and np.isfinite(ali2_lim):
            da_li = float(ali1 - ali2_lim)  # lower bound on excess of Star 1
        elif np.isfinite(ali2) and np.isfinite(ali1_lim):
            da_li = float(ali1_lim - ali2)  # upper bound (Star 2 detected, Star 1 undetected -> negative!)

        if np.isfinite(m_earth) and m_earth > 0.2:
            if rich_idx == 1:
                m_cz = dss.estimate_m_cz(sol["teff_A_spec"], feh1_spec)
                a_base = ali2_lim if np.isfinite(ali2_lim) else 1.0
            else:
                m_cz = dss.estimate_m_cz(t2, feh2_spec)
                a_base = ali1_lim if np.isfinite(ali1_lim) else 1.0
            pred_dli = dss.predict_li_excess(m_earth, m_cz, a_base)

    # UVES-Blue Be II 3131.07 A using dedicated UV Fe I CCF mask (3581-3903 A inside Blue 346!)
    be_res = None
    ew_be1, ew_be2, dew_be_12, e_dew_be, da_be_12 = np.nan, np.nan, np.nan, np.nan, np.nan
    if blue1 and blue2:
        uv_fe_mask = np.array([
            3581.193, 3585.319, 3608.859, 3618.768, 3631.463, 3647.842,
            3705.566, 3719.935, 3722.563, 3734.864, 3737.131, 3745.561,
            3748.262, 3749.485, 3758.233, 3763.789, 3767.192, 3787.880,
            3815.840, 3820.425, 3824.444, 3825.881, 3827.823, 3834.222,
            3840.437, 3841.048, 3849.967, 3856.372, 3859.911, 3878.018,
            3878.573, 3886.282, 3899.707, 3902.946,
        ])
        b1_sp = sm.coadd_star_spectra(blue1, inst, uv_fe_mask, max_exp=8)
        b2_sp = sm.coadd_star_spectra(blue2, inst, uv_fe_mask, max_exp=8)
        bp = pick_best_overlap_band(b1_sp, b2_sp) if (b1_sp and b2_sp) else None
        if bp is not None:
            be_res = sm.measure_be_pair(bp[0], bp[1])
            if be_res is not None:
                ew_be1 = be_res["ew_be3131_A"]
                ew_be2 = be_res["ew_be3131_B"]
                dew_be_12 = be_res["dew_be3131_A_minus_B"]
                e_dew_be = be_res["e_dew_be3131"]
                a_be1 = dsp.invert_abund_for_ew(atm1, 3131.066, 4, 1, 0.0, -0.468, ew_be1, vt1)
                a_be2 = dsp.invert_abund_for_ew(atm2, 3131.066, 4, 1, 0.0, -0.468, ew_be2, vt2)
                if np.isfinite(a_be1) and np.isfinite(a_be2):
                    da_be_12 = float(a_be1 - a_be2)

    rv1, rv2 = spec1["rv_med"], spec2["rv_med"]
    fw1, fw2 = spec1["fwhm_med"], spec2["fwhm_med"]
    sb2_max = float(max(spec1["sb2_max"], spec2["sb2_max"]))
    fw_ratio = float(max(fw1, fw2) / max(min(fw1, fw2), 0.1)) if (np.isfinite(fw1) and np.isfinite(fw2)) else np.nan
    cont_snr_1 = float(1.0 / max(clean_lines["rms_cont_A"].median(), 1e-4))
    cont_snr_2 = float(1.0 / max(clean_lines["rms_cont_B"].median(), 1e-4))

    out = {
        "pair_key": pkey,
        "instrument": inst,
        "status": "ok",
        "source_id1": int(row_d["source_id1"]),
        "source_id2": int(row_d["source_id2"]),
        "target1": row_d["target1"],
        "target2": row_d["target2"],
        "lit_paper": row_d.get("lit_paper"),
        "lit_label": row_d.get("lit_label"),
        "lit_engulf": row_d.get("lit_engulf"),
        "pass_twin_astrom": bool(row_d.get("pass_twin_astrom", False)),
        "is_cluster": bool(row_d.get("is_cluster", False)),
        "pair_sep_as": float(row_d["pair_sep_as"]),
        "sep_au": float(row_d.get("sep_au_dr4", np.nan)),
        "gmag_1": float(row_d.get("gmag_dr4_1", np.nan)),
        "gmag_2": float(row_d.get("gmag_dr4_2", np.nan)),
        "teff_dr4_1": t1,
        "teff_dr4_2": t2,
        "logg_dr4_1": g1,
        "logg_dr4_2": g2,
        "feh_B_spec": feh2_spec,
        "teff_1_spec": sol["teff_A_spec"],
        "logg_1_spec": sol["logg_A_spec"],
        "dteff_spec_12": sol["dteff_spec"],
        "dlogg_spec_12": sol["dlogg_spec"],
        "dvt_spec_12": sol["dvt_spec"],
        "n_exp_1": spec1["n_exp"],
        "n_exp_2": spec2["n_exp"],
        "snr_eff_1": spec1["snr_eff"],
        "snr_eff_2": spec2["snr_eff"],
        "cont_snr_1": cont_snr_1,
        "cont_snr_2": cont_snr_2,
        "spec_res_1": spec1["spec_res"],
        "spec_res_2": spec2["spec_res"],
        "rv_1": rv1,
        "rv_2": rv2,
        "drv_ccf": abs(rv1 - rv2),
        "fwhm_1": fw1,
        "fwhm_2": fw2,
        "fwhm_ratio": fw_ratio,
        "sb2_max": sb2_max,
        "w_min": float(max(spec1["wave_rest"][0], spec2["wave_rest"][0])),
        "w_max": float(min(spec1["wave_rest"][-1], spec2["wave_rest"][-1])),
        "n_raw_lines": int(len(raw_lines)),
        "n_clean_lines": int(len(clean_lines)),
        "n_elems": int(len(elems)),
        "n_fe1": sol["n_fe1"],
        "n_fe2": sol["n_fe2"],
        "fe1_line_std": sol["fe1_line_std"],
        "fe1_dx_12": sol["fe1_dx"],
        "fe2_dx_12": sol["fe2_dx"],
        "tc_slope_12": slope_12,
        "e_tc_slope_12": e_slope_12,
        "z_tc_12": z_slope_12,
        "tc_slope_gaia_12": slope_g,
        "chi2_tc_12": chi2_12,
        "z_loo_min_12": z_loo_min,
        "z_noco_12": z_noco,
        "vol_dx_12": vol_dx,
        "vol_err": vol_err,
        "ref_dx_12": ref_dx,
        "ref_err": ref_err,
        "sproc_dx_12": sp_dx,
        "sproc_err": sp_err,
        "ref_minus_vol_12": ref_minus_vol,
        "ref_minus_vol_err": ref_minus_vol_err,
        "rich_star": rich_idx,
        "m_earth": m_earth,
        "e_m_earth": e_m_earth,
        "dchi2_mass": dchi2_mass,
        "m_earth_off": m_off,
        "dchi2_off": dchi2_off,
        "ew_li1": ew_li1,
        "ew_li2": ew_li2,
        "e_ew_li1": e_ew_li1,
        "e_ew_li2": e_ew_li2,
        "ali1": ali1,
        "ali2": ali2,
        "ali1_lim": ali1_lim,
        "ali2_lim": ali2_lim,
        "da_li_12": da_li,
        "pred_dli_mag": pred_dli,
        "ew_be3131_1": ew_be1,
        "ew_be3131_2": ew_be2,
        "dew_be3131_12": dew_be_12,
        "e_dew_be3131": e_dew_be,
        "da_be_12": da_be_12,
        "elems_dict": elems,
        "spec_opt_dps1": sel1,
        "spec_opt_dps2": sel2,
    }
    return out


def _worker_star(task_tuple):
    r_d, eso_meta_sub, curated, mask_waves, mask_weights = task_tuple
    res = analyze_one_pair(r_d, eso_meta_sub, curated, mask_waves, mask_weights)
    if res is not None:
        res["sample_role"] = r_d["sample_role"]
        res["n_bright_nbr_10as_max"] = int(max(r_d.get("n_bright_nbr_10as_1", 0), r_d.get("n_bright_nbr_10as_2", 0)))
    return r_d, res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-pkl", type=str, default=None)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--test-controls", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    eso = pd.read_pickle(WORK_DIR / "eso_obscore_all.pkl")
    eso_idx = eso.drop_duplicates("dp_id").set_index("dp_id")[["em_min", "em_max", "em_res_power", "snr"]]
    eso_meta = eso_idx.to_dict("index")

    twins = pd.read_pickle(WORK_DIR / "eso_twins_vetted.pkl")
    iso_twins = twins[~twins["is_cluster"].fillna(False)].copy()
    iso_twins["sample_role"] = np.where(iso_twins["lit_paper"].notna(), "twin_and_lit", "candidate_twin")

    ctrls = pd.read_pickle(WORK_DIR / "eso_controls.pkl")
    ctrls["sample_role"] = "lit_control"

    queue = pd.concat([iso_twins, ctrls], ignore_index=True)
    if args.extra_pkl:
        ext = pd.read_pickle(args.extra_pkl)
        ext["sample_role"] = "extra_candidate"
        queue = pd.concat([queue, ext], ignore_index=True)
    queue = queue.drop_duplicates(["instrument", "pair_key"]).reset_index(drop=True)
    if args.test_controls:
        keep_lbl = ["HD129171", "HD133131", "HIP34407", "Zeta Ret", "HD20781", "HIP47836", "HIP44858", "HD135101", "HD103431"]
        pat = "|".join(keep_lbl)
        queue = queue[queue["lit_label"].astype(str).str.contains(pat, regex=True, na=False)].reset_index(drop=True)
    if args.max_pairs > 0:
        queue = queue.head(args.max_pairs)

    curated = pd.read_csv(DATA_DIR / "curated_linelist.csv")
    # Exclude K I 7698.97 (ISM + severe NLTE + single line) and keep elements in ATOM_DATA
    curated = curated[curated["ion"].astype(int).isin(dsp.ATOM_DATA) & (curated["ion"].astype(int) != 19)].reset_index(drop=True)
    fe_ccf = curated[(curated["ion"].isin([26.0, 26.1, 22.0, 22.1, 24.0])) & (curated["wave"].between(3850.0, 8800.0))]
    mask_waves = fe_ccf["wave"].to_numpy()
    mask_weights = np.ones(len(mask_waves))

    print(f"Total (instrument, pair) spectral targets to analyze: {len(queue)} ({queue['pair_key'].nunique()} unique pairs)", flush=True)
    print(queue.groupby(["instrument", "sample_role"]).size().to_string(), flush=True)

    # Incremental cache so interruptions don't lose progress
    out_cache = WORK_DIR / "eso_diff_results.pkl"
    existing = pd.read_pickle(out_cache).to_dict("records") if (out_cache.exists() and not args.refresh and not args.test_controls) else []
    done_keys = {(r["instrument"], r["pair_key"]) for r in existing}
    results = list(existing)

    tasks = []
    for _, row in queue.iterrows():
        k = (str(row["instrument"]), str(row["pair_key"]))
        if k in done_keys:
            continue
        r_d = row.to_dict()
        sub_ids = sorted(set(list(r_d["all_dps_1"]) + list(r_d["all_dps_2"])))
        meta_sub = {dp: eso_meta[dp] for dp in sub_ids if dp in eso_meta}
        tasks.append((r_d, meta_sub, curated, mask_waves, mask_weights))

    t0 = time.time()
    n_done = 0
    n_tot = len(tasks)
    if n_tot > 0:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.workers, n_tot), mp_context=ctx) as ex:
            futs = {ex.submit(_worker_star, t): t[0] for t in tasks}
            for fut in as_completed(futs):
                n_done += 1
                r_orig = futs[fut]
                lbl = r_orig.get("lit_label") or r_orig.get("target1", "")
                try:
                    r_d, res = fut.result()
                    if res is not None:
                        results.append(res)
                        if res["status"] == "ok":
                            print(
                                f"[{n_done}/{n_tot} {time.time()-t0:.0f}s] {res['instrument']:8s} {str(lbl)[:22]:22s} | "
                                f"nL={res['n_clean_lines']:3d} nE={res['n_elems']:2d} stdFe={res['fe1_line_std']:.3f} | "
                                f"Fe={res['fe1_dx_12']:+.3f} R-V={res['ref_minus_vol_12']:+.3f} "
                                f"Tc={res['tc_slope_12']:+.4f}({res['z_tc_12']:+.1f}s) "
                                f"ME={res['m_earth']:.2f}(dc={res['dchi2_mass']:.1f}) dLi={res['da_li_12']:+.2f}",
                                flush=True,
                            )
                        else:
                            print(f"[{n_done}/{n_tot}] {res['instrument']:8s} {str(lbl)[:22]:22s} -> {res['status']}", flush=True)
                except (RuntimeError, ValueError, OSError, LookupError) as e:
                    err_status = f"worker_error:{type(e).__name__}:{str(e)[:80]}"
                    print(f"[{n_done}/{n_tot}] {r_orig.get('instrument',''):8s} {str(lbl)[:22]:22s} -> {err_status}", flush=True)
                    results.append({
                        "instrument": r_orig["instrument"],
                        "pair_key": r_orig["pair_key"],
                        "target1": r_orig.get("target1"),
                        "target2": r_orig.get("target2"),
                        "sample_role": r_orig.get("sample_role"),
                        "status": err_status,
                    })
                if not args.test_controls and (n_done % 5 == 0 or n_done == n_tot):
                    pd.DataFrame(results).to_pickle(out_cache)

    if args.test_controls:
        df_res = pd.DataFrame(results)
        df_res.to_pickle(WORK_DIR / "eso_test_controls_results.pkl")
        print(f"\nTest controls finished in {time.time()-t0:.1f}s ({len(df_res)} rows)", flush=True)
    else:
        df_res = pd.DataFrame(results)
        df_res.to_pickle(out_cache)
        cols_csv = [c for c in df_res.columns if c not in ("elems_dict", "spec_opt_dps1", "spec_opt_dps2")]
        df_res[cols_csv].to_csv(WORK_DIR / "eso_diff_summary.csv", index=False)
        print(f"\nSaved {len(df_res)} rows to {out_cache} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
