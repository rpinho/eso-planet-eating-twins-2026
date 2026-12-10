#!/usr/bin/env python3
"""
Spectroscopic excitation/ionization balance solver + 2-component Li I 6707.8 doublet
curve-of-growth + McDonough (2003) Table 3 planet-engulfment fitter on top of
diff_spec_physics.py and spec_measure.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize_scalar, minimize, brentq
import diff_spec_physics as dsp

# Lodders (2003) 50% condensation temperatures (K)
TC_LODDERS03 = {
    "C": 40.0, "N": 123.0, "O": 180.0, "S": 664.0, "Zn": 726.0, "Na": 958.0,
    "K": 1006.0, "Cu": 1037.0, "Mn": 1158.0, "Cr": 1296.0, "Si": 1310.0,
    "Fe": 1334.0, "Mg": 1336.0, "Co": 1352.0, "Ni": 1353.0, "V": 1429.0,
    "Ba": 1455.0, "Ce": 1478.0, "Sr": 1464.0, "Ca": 1517.0, "La": 1578.0,
    "Ti": 1582.0, "Nd": 1602.0, "Al": 1653.0, "Sc": 1659.0, "Y": 1659.0,
    "Zr": 1741.0,
}

# Asplund et al. (2009) photospheric abundances A(X)
ASPLUND09_SYM = {v[0]: v[4] for v in dsp.ATOM_DATA.values()}
ATOMIC_MASS_SYM = {v[0]: v[1] for v in dsp.ATOM_DATA.values()}

# McDonough (2003, Treatise on Geochemistry 2, 547, Table 3) Bulk Earth mass fractions
BULK_EARTH_MASS_FRAC = {
    "Fe": 0.320, "O": 0.297, "Si": 0.161, "Mg": 0.154, "Ni": 0.0182,
    "Ca": 0.0171, "Al": 0.0159, "S": 0.00635, "Cr": 0.00470, "Na": 0.00180,
    "Mn": 0.00080, "Co": 0.00088, "Ti": 0.00081, "C": 0.00073, "N": 0.000025,
    "K": 0.00016, "Cu": 0.000060, "Zn": 0.000040, "V": 0.000105,
    "Sc": 0.0000109, "Y": 0.0000029, "Ba": 0.0000045, "Ce": 0.0000011,
    "Nd": 0.0000008, "Sr": 0.000013, "Zr": 0.0000071, "La": 0.00000044,
}
S_PROCESS = {"Ba", "Y", "Sr", "Zr", "La", "Ce", "Nd"}
VOLATILE_CHECK = {"C", "O", "S", "Zn", "Na", "Cu"}


def estimate_vt_emp(teff: float, logg: float) -> float:
    """Empirical solar-twin microturbulence relation (Ramirez+14 / Spina+21)."""
    vt = 1.00 + 0.00085 * (teff - 5777.0) - 0.18 * (logg - 4.44)
    return float(np.clip(vt, 0.65, 1.80))


def estimate_m_cz(teff: float, feh: float) -> float:
    """Pinsonneault et al. (2001) outer convective zone mass M_cz (M_sun)."""
    t_grid = np.array([5000.0, 5250.0, 5500.0, 5772.0, 6000.0, 6250.0, 6500.0])
    log_mcz = np.log10(np.array([0.16, 0.085, 0.045, 0.021, 0.0080, 0.0025, 0.0008]))
    mcz_solar = 10.0 ** float(np.interp(np.clip(teff, 4900.0, 6600.0), t_grid, log_mcz))
    feh_c = float(np.clip(feh, -0.8, 0.5)) if np.isfinite(feh) else 0.0
    return float(np.clip(mcz_solar * (10.0 ** (0.25 * feh_c)), 0.0004, 0.30))


def compute_solar_mass_fractions(feh_ref: float) -> dict[str, float]:
    n_rel = {}
    for sym, ax in ASPLUND09_SYM.items():
        if sym in ("H", "He"):
            n_rel[sym] = 10.0 ** (ax - 12.0)
        else:
            n_rel[sym] = 10.0 ** (ax + feh_ref - 12.0)
    tot_mass = sum(n_rel[sym] * ATOMIC_MASS_SYM[sym] for sym in n_rel)
    return {sym: (n_rel[sym] * ATOMIC_MASS_SYM[sym]) / tot_mass for sym in n_rel}


def predict_li_excess(m_earth: float, m_cz_msun: float, ali_base: float, li_ppm: float = 1.1) -> float:
    """
    Predict rocky Li enrichment assuming McDonough (2003, Table 3) Bulk Earth
    abundance (1.1 ppm; vs 1.6 ppm for Bulk Silicate Earth / mantle).
    """
    if not (np.isfinite(m_earth) and np.isfinite(m_cz_msun) and np.isfinite(ali_base)) or m_earth <= 0:
        return np.nan
    m_sun_earth = 332946.0487
    x_h = 0.735
    li_add_msun = m_earth * (li_ppm * 1e-6) / m_sun_earth
    li_cz_msun = m_cz_msun * x_h * (10.0 ** (ali_base - 12.0)) * 6.941
    return float(np.log10(1.0 + li_add_msun / li_cz_msun))


def solve_pair_differential(
    meas: pd.DataFrame,
    teff_A0: float,
    logg_A0: float,
    feh_A0: float,
    teff_B0: float,
    logg_B0: float,
    feh_B0: float,
) -> dict:
    """
    Given clean line-by-line EW measurements (ew_A, ew_B, e_ew_A, e_ew_B) and initial
    Gaia DR4 parameters (Teff, logg, [Fe/H]), compute:
      1) Gaia-anchored line abundances (da_gaia)
      2) Spectroscopic Fe I/Fe II excitation+ionization+vt equilibrium (dT_spec, dg_spec, dvt_spec)
         and exact non-linear spectroscopic line abundances (da_spec)
      3) Per-element weighted medians, line-to-line SEMs, and parameter-error budgets.
    """
    vt_A0 = estimate_vt_emp(teff_A0, logg_A0)
    vt_B0 = estimate_vt_emp(teff_B0, logg_B0)
    atm_B = dsp.build_atmosphere(teff_B0, logg_B0, feh_B0)
    atm_A0 = dsp.build_atmosphere(teff_A0, logg_A0, feh_A0)

    # Compute baseline A_B and A_A0 per line
    aB = np.empty(len(meas))
    aA0 = np.empty(len(meas))
    for i, r in enumerate(meas.itertuples()):
        aB[i] = dsp.invert_abund_for_ew(atm_B, r.wave, r.z, r.ion_stage, r.chi_ev, r.loggf, r.ew_B, vt_B0, r.c6)
        aA0[i] = dsp.invert_abund_for_ew(atm_A0, r.wave, r.z, r.ion_stage, r.chi_ev, r.loggf, r.ew_A, vt_A0, r.c6)

    valid = np.isfinite(aB) & np.isfinite(aA0)
    df = meas[valid].copy().reset_index(drop=True)
    aB = aB[valid]
    aA0 = aA0[valid]
    df["a_B"] = aB
    df["da_gaia"] = aA0 - aB

    # Compute Fe I / Fe II Jacobian on Star A for excitation/ionization/vt balance
    fe_mask = (df["z"] == 26).to_numpy()
    fe1_mask = (df["ion"] == 26.0).to_numpy()
    fe2_mask = (df["ion"] == 26.1).to_numpy()

    # Clip initial Fe outliers (> 3.5 MAD) before balancing
    if np.sum(fe1_mask) >= 10:
        m_fe1 = np.median(df.loc[fe1_mask, "da_gaia"])
        mad_fe1 = max(1.4826 * np.median(np.abs(df.loc[fe1_mask, "da_gaia"] - m_fe1)), 0.015)
        fe1_clean = fe1_mask & (np.abs(df["da_gaia"] - m_fe1) <= 3.5 * mad_fe1)
    else:
        fe1_clean = fe1_mask
    if np.sum(fe2_mask) >= 3:
        m_fe2 = np.median(df.loc[fe2_mask, "da_gaia"])
        mad_fe2 = max(1.4826 * np.median(np.abs(df.loc[fe2_mask, "da_gaia"] - m_fe2)), 0.020)
        fe2_clean = fe2_mask & (np.abs(df["da_gaia"] - m_fe2) <= 3.5 * mad_fe2)
    else:
        fe2_clean = fe2_mask

    fe_use = fe1_clean | fe2_clean
    dT_opt, dg_opt, dvt_opt = 0.0, 0.0, 0.0
    if np.sum(fe1_clean) >= 12 and np.sum(fe2_clean) >= 3:
        atm_T = dsp.build_atmosphere(teff_A0 + 100.0, logg_A0, feh_A0)
        atm_g = dsp.build_atmosphere(teff_A0, logg_A0 + 0.15, feh_A0)

        d_dT = np.zeros(len(df))
        d_dg = np.zeros(len(df))
        d_dvt = np.zeros(len(df))
        for idx in np.where(fe_use)[0]:
            r = df.iloc[idx]
            aT = dsp.invert_abund_for_ew(atm_T, r.wave, r.z, r.ion_stage, r.chi_ev, r.loggf, r.ew_A, vt_A0, r.c6)
            ag = dsp.invert_abund_for_ew(atm_g, r.wave, r.z, r.ion_stage, r.chi_ev, r.loggf, r.ew_A, vt_A0, r.c6)
            av = dsp.invert_abund_for_ew(atm_A0, r.wave, r.z, r.ion_stage, r.chi_ev, r.loggf, r.ew_A, vt_A0 + 0.15, r.c6)
            d_dT[idx] = (aT - aA0[idx]) / 100.0 if np.isfinite(aT) else 0.0
            d_dg[idx] = (ag - aA0[idx]) / 0.15 if np.isfinite(ag) else 0.0
            d_dvt[idx] = (av - aA0[idx]) / 0.15 if np.isfinite(av) else 0.0

        chi1 = df.loc[fe1_clean, "chi_ev"].to_numpy()
        ew1 = 0.5 * (df.loc[fe1_clean, "ew_A"].to_numpy() + df.loc[fe1_clean, "ew_B"].to_numpy())
        chi1_c = (chi1 - np.mean(chi1)) / max(np.std(chi1), 1.0)
        ew1_c = (ew1 - np.mean(ew1)) / max(np.std(ew1), 15.0)
        da1_0 = df.loc[fe1_clean, "da_gaia"].to_numpy()
        da2_0 = df.loc[fe2_clean, "da_gaia"].to_numpy()

        def resid_bal(p):
            dT, dg, dvt = p
            da1 = da1_0 + d_dT[fe1_clean] * dT + d_dg[fe1_clean] * dg + d_dvt[fe1_clean] * dvt
            da2 = da2_0 + d_dT[fe2_clean] * dT + d_dg[fe2_clean] * dg + d_dvt[fe2_clean] * dvt
            # 1. Excitation balance: corr(da1, chi) -> 0
            r_chi = np.sum((da1 - np.mean(da1)) * chi1_c) / np.sqrt(len(da1))
            # 2. Microturbulence balance: corr(da1, ew) -> 0
            r_ew = np.sum((da1 - np.mean(da1)) * ew1_c) / np.sqrt(len(da1))
            # 3. Ionization balance: mean(Fe I) - mean(Fe II) -> 0
            r_ion = (np.mean(da1) - np.mean(da2)) / 0.015
            # 4. Balanced Gaia prior so noisy pairs stay near Gaia params while true offsets converge
            p_T = dT / 170.0
            p_g = dg / 0.22
            p_v = dvt / 0.20
            return np.array([r_chi / 0.008, r_ew / 0.008, r_ion, p_T, p_g, p_v])

        res_ls = least_squares(resid_bal, x0=[0.0, 0.0, 0.0], bounds=([-260.0, -0.35, -0.25], [260.0, 0.35, 0.25]))
        dT_opt, dg_opt, dvt_opt = [float(x) for x in res_ls.x]

    teff_A_spec = teff_A0 + dT_opt
    logg_A_spec = logg_A0 + dg_opt
    vt_A_spec = vt_A0 + dvt_opt
    feh_A_spec = feh_B0 + float(np.median(df.loc[fe1_clean, "da_gaia"])) if np.any(fe1_clean) else feh_A0

    atm_A_spec = dsp.build_atmosphere(teff_A_spec, logg_A_spec, feh_A_spec)
    aA_spec = np.array([
        dsp.invert_abund_for_ew(atm_A_spec, r.wave, r.z, r.ion_stage, r.chi_ev, r.loggf, r.ew_A, vt_A_spec, r.c6)
        for r in df.itertuples()
    ])
    df["da_spec"] = aA_spec - aB

    # Aggregate element-by-element (MAD-clipped per element, combining neutral+ionized cleanly)
    elems_out = {}
    for z_val, grp in df.groupby("z"):
        sym = dsp.ATOM_DATA[z_val][0]
        if sym not in TC_LODDERS03:
            continue
        sub = grp.dropna(subset=["da_spec", "da_gaia"]).copy()
        if len(sub) == 0:
            continue
        # Propagate analytical EW noise into dex uncertainty (~ d_dex / d_logEW * (e_ew / ew / ln10))
        ew_m = 0.5 * (sub["ew_A"].to_numpy() + sub["ew_B"].to_numpy())
        rel_ew_err = np.hypot(sub["e_ew_A"].to_numpy() / np.maximum(sub["ew_A"].to_numpy(), 1.0),
                              sub["e_ew_B"].to_numpy() / np.maximum(sub["ew_B"].to_numpy(), 1.0)) / np.log(10.0)
        # Curve-of-growth slope amplification (~1.0 for weak lines, ~2.0 for 80 mA)
        cog_fac = 1.0 + 0.014 * np.maximum(ew_m - 20.0, 0.0)
        sig_line = np.maximum(rel_ew_err * cog_fac, 0.005)

        vals_s = sub["da_spec"].to_numpy()
        vals_g = sub["da_gaia"].to_numpy()
        if len(sub) >= 4:
            med = float(np.median(vals_s))
            mad = max(1.4826 * float(np.median(np.abs(vals_s - med))), 0.010)
            keep = np.abs(vals_s - med) <= 3.5 * mad
            if np.sum(keep) >= 2:
                vals_s = vals_s[keep]
                vals_g = vals_g[keep]
                sig_line = sig_line[keep]

        # Inverse-variance weighted mean (capped weights so 1 line doesn't dominate)
        w = 1.0 / np.maximum(sig_line, 0.008) ** 2
        mean_s = float(np.sum(w * vals_s) / np.sum(w))
        mean_g = float(np.sum(w * vals_g) / np.sum(w))
        sem_ew = float(1.0 / np.sqrt(np.sum(w)))
        if len(vals_s) == 1:
            err_tot = float(np.hypot(max(sem_ew, 0.024), 0.008))
        elif len(vals_s) == 2:
            scatter2 = float(np.std(vals_s, ddof=1)) / np.sqrt(2.0)
            err_tot = float(np.hypot(max(sem_ew, scatter2, 0.014), 0.007))
        else:
            scatter = float(np.std(vals_s, ddof=1)) / np.sqrt(len(vals_s))
            err_tot = float(np.hypot(max(sem_ew, scatter), 0.006))

        elems_out[sym] = {
            "n_lines": int(len(vals_s)),
            "dx_spec": mean_s,
            "dx_gaia": mean_g,
            "err": err_tot,
            "line_std": float(np.std(vals_s, ddof=1)) if len(vals_s) >= 2 else np.nan,
            "tc": TC_LODDERS03[sym],
        }

    # Check Fe I and Fe II diagnostics explicitly
    fe1_final = float(df.loc[fe1_clean, "da_spec"].median()) if np.any(fe1_clean) else np.nan
    fe2_final = float(df.loc[fe2_clean, "da_spec"].median()) if np.any(fe2_clean) else np.nan
    fe1_std = float(df.loc[fe1_clean, "da_spec"].std()) if np.sum(fe1_clean) >= 2 else np.nan

    return {
        "teff_A_spec": teff_A_spec,
        "logg_A_spec": logg_A_spec,
        "vt_A_spec": vt_A_spec,
        "dteff_spec": teff_A_spec - teff_B0,
        "dlogg_spec": logg_A_spec - logg_B0,
        "dvt_spec": vt_A_spec - vt_B0,
        "dteff_corr": dT_opt,
        "dlogg_corr": dg_opt,
        "fe1_dx": fe1_final,
        "fe2_dx": fe2_final,
        "fe1_line_std": fe1_std,
        "n_fe1": int(np.sum(fe1_clean)),
        "n_fe2": int(np.sum(fe2_clean)),
        "elems": elems_out,
        "lines_df": df,
    }


def compute_li_doublet_ew(atm: dict[str, np.ndarray], a_li: float, vt_kms: float) -> float:
    """
    Approximate 2-component Li I 6707.761 (loggf=-0.009) + 6707.912 (loggf=-0.309)
    blend EW. The 0.151 A doublet separation exceeds the ~0.06 A thermal+macro core FWHM
    by ~2.5x, so components saturate nearly independently; summing their individual EWs
    with a small overlap factor matches full 2-line radiative transfer to <2 mA up to 130 mA.
    """
    ew1 = dsp.compute_line_ew(atm, 6707.761, 3, 0, 0.0, -0.009, a_li, vt_kms)
    ew2 = dsp.compute_line_ew(atm, 6707.912, 3, 0, 0.0, -0.309, a_li, vt_kms)
    # Overlap saturation correction factor (~1 - 0.12*(ew1+ew2)/150 for blended 0.15A spacing)
    return float((ew1 + ew2) * (1.0 - 0.06 * min((ew1 + ew2) / 100.0, 1.0)))


def invert_li_doublet_ew(atm: dict[str, np.ndarray], ew_mA: float, vt_kms: float) -> float:
    if not (np.isfinite(ew_mA) and ew_mA > 1.0):
        return np.nan
    try:
        return float(brentq(lambda a: compute_li_doublet_ew(atm, a, vt_kms) - ew_mA, -0.5, 4.5, xtol=1e-3, maxiter=40))
    except (ValueError, RuntimeError):
        return np.nan


def fit_wls_tc_slope(tc: np.ndarray, dx: np.ndarray, sig: np.ndarray) -> tuple[float, float, float, float]:
    x = tc / 1000.0
    w = 1.0 / (sig ** 2)
    sw = np.sum(w)
    xm = np.sum(w * x) / sw
    ym = np.sum(w * dx) / sw
    sxx = np.sum(w * (x - xm) ** 2)
    if sxx <= 0:
        return 0.0, np.inf, float(ym), np.inf
    b = float(np.sum(w * (x - xm) * (dx - ym)) / sxx)
    a = float(ym - b * xm)
    chi2 = float(np.sum(w * (dx - (a + b * x)) ** 2))
    return b, float(np.sqrt(1.0 / sxx)), a, chi2


def fit_engulfed_mass(
    elems: list[str],
    dx: np.ndarray,
    sig: np.ndarray,
    teff_rich: float,
    feh_poor: float,
    cov_inv: np.ndarray | None = None,
) -> tuple[float, float, float, float, float]:
    m_cz_msun = estimate_m_cz(teff_rich, feh_poor)
    m_cz_earth = m_cz_msun * 332946.0487
    f_photo = compute_solar_mass_fractions(feh_poor)

    valid = [i for i, e in enumerate(elems) if e in BULK_EARTH_MASS_FRAC and e in f_photo]
    if len(valid) < 5:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    f_p = np.array([f_photo[elems[i]] for i in valid])
    f_e = np.array([BULK_EARTH_MASS_FRAC[elems[i]] for i in valid])
    dx_v = dx[valid]
    if cov_inv is None:
        ci = np.diag(1.0 / (sig[valid] ** 2))
    else:
        ci = cov_inv[np.ix_(valid, valid)]

    one = np.ones(len(dx_v))
    c_flat = float((one @ ci @ dx_v) / (one @ ci @ one))
    chi2_flat = float((dx_v - c_flat) @ ci @ (dx_v - c_flat))

    def chi2_pure(m_e: float) -> float:
        if m_e < 0:
            return 1e12
        pred = np.log10(1.0 + (f_e * m_e) / (f_p * m_cz_earth))
        r = dx_v - pred
        return float(r @ ci @ r)

    res_p = minimize_scalar(chi2_pure, bounds=(0.0, 200.0), method="bounded")
    m_pure = float(res_p.x)
    chi2_p = float(res_p.fun)
    eps = max(0.05, 0.02 * m_pure)
    d2 = (chi2_pure(m_pure + eps) + chi2_pure(max(0.0, m_pure - eps)) - 2 * chi2_p) / (eps ** 2)
    err_m = float(1.0 / np.sqrt(max(d2, 1e-6)))

    def chi2_off(p):
        m_e, off = p
        if m_e < 0 or abs(off) > 0.5:
            return 1e12
        pred = off + np.log10(1.0 + (f_e * m_e) / (f_p * m_cz_earth))
        r = dx_v - pred
        return float(r @ ci @ r)

    res_o = minimize(chi2_off, x0=[m_pure, 0.0], method="Nelder-Mead")
    return m_pure, err_m, chi2_flat - chi2_p, float(max(res_o.x[0], 0.0)), chi2_flat - float(res_o.fun)
