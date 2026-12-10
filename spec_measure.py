#!/usr/bin/env python3
"""
Clean ESO Phase 3 1D FITS spectrum loader, CCF RV aligner, multi-exposure co-adder,
and twin-synchronized local continuum & line-by-line EW / depth / Li / Be fitter.
"""
from __future__ import annotations

import io
import pathlib
import time
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from scipy.optimize import curve_fit

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

CACHE_FITS = pathlib.Path("work/fits_cache")
C_KMS = 299792.458


def vac_to_air_angstrom(wave_vac: np.ndarray) -> np.ndarray:
    """IAU standard Morton (2000) / Birch & Downs (1994) vacuum -> air conversion (>2000 A)."""
    s2 = (1e4 / np.maximum(wave_vac, 2000.0)) ** 2
    n = 1.0 + 0.0000834254 + 0.02406147 / (130.0 - s2) + 0.00015998 / (38.9 - s2)
    return wave_vac / n


def download_eso_fits(dp_id: str) -> bytes:
    path = CACHE_FITS / f"{dp_id}.fits"
    if path.exists() and path.stat().st_size > 1024:
        return path.read_bytes()
    url = f"https://dataportal.eso.org/dataPortal/file/{dp_id}"
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            if len(r.content) < 1024:
                raise RuntimeError(f"Empty FITS for {dp_id}")
            CACHE_FITS.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
            return r.content
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("Unreachable")


def load_eso_1d_spectrum(dp_id: str, instrument: str) -> dict:
    """
    Parse an ESO Phase 3 1D spectrum FITS into uniform rest-frame air Angstrom arrays:
      wave_air (sorted, finite), flux, err, specsys, berv, res_power, snr_hdr, mjd_obs.
    """
    raw = download_eso_fits(dp_id)
    with fits.open(io.BytesIO(raw)) as hdul:
        h0 = hdul[0].header
        d = hdul[1].data[0]
        cols = set(hdul[1].columns.names)

        if instrument == "ESPRESSO" and "WAVE_AIR" in cols:
            wave_air = np.asarray(d["WAVE_AIR"], dtype=np.float64)
        elif instrument == "ESPRESSO":
            wave_air = vac_to_air_angstrom(np.asarray(d["WAVE"], dtype=np.float64))
        else:
            wave_air = np.asarray(d["WAVE"], dtype=np.float64)

        if instrument == "UVES" and "FLUX_REDUCED" in cols:
            flux = np.asarray(d["FLUX_REDUCED"], dtype=np.float64)
            err = np.asarray(d["ERR_REDUCED"], dtype=np.float64) if "ERR_REDUCED" in cols else np.full_like(flux, np.nan)
            qual = np.asarray(d["QUAL_REDUCED"], dtype=np.int64) if "QUAL_REDUCED" in cols else np.zeros_like(flux, dtype=np.int64)
        else:
            flux = np.asarray(d["FLUX"], dtype=np.float64)
            err = np.asarray(d["ERR"], dtype=np.float64) if "ERR" in cols else np.full_like(flux, np.nan)
            qual = np.asarray(d["QUAL"], dtype=np.int64) if "QUAL" in cols else np.zeros_like(flux, dtype=np.int64)

        good = np.isfinite(wave_air) & np.isfinite(flux) & (qual == 0)
        # Filter negative cosmic / dead edges if >20% of positive continuum
        wave_air = wave_air[good]
        flux = flux[good]
        err = err[good]
        order = np.argsort(wave_air)
        wave_air = wave_air[order]
        flux = flux[order]
        err = err[order]

        # Remove duplicate wavelengths if any
        uniq = np.concatenate([[True], np.diff(wave_air) > 1e-6])
        wave_air, flux, err = wave_air[uniq], flux[uniq], err[uniq]

        return {
            "dp_id": dp_id,
            "instrument": instrument,
            "wave_air": wave_air,
            "flux": flux,
            "err": err,
            "specsys": str(h0.get("SPECSYS", "UNKNOWN")).strip(),
            "berv": float(h0.get("HIERARCH ESO DRS BERV", h0.get("HIERARCH ESO QC BERV", np.nan))),
            "radvel_hdr": float(h0.get("HIERARCH ESO QC CCF RV", h0.get("HIERARCH ESO TEL TARG RADVEL", np.nan))),
            "snr_hdr": float(h0.get("SNR", np.nan)),
            "spec_res": float(h0.get("SPEC_RES", np.nan)),
            "mjd_obs": float(h0.get("MJD-OBS", np.nan)),
        }


def measure_rv_ccf(
    wave_air: np.ndarray,
    flux: np.ndarray,
    mask_waves: np.ndarray,
    mask_weights: np.ndarray | None = None,
    v_min: float = -260.0,
    v_max: float = 260.0,
    v_step: float = 0.5,
) -> dict:
    """
    Fast binary/weighted line-mask Cross-Correlation Function (CCF) RV measurement
    on a continuum-flattened copy of the spectrum. Returns rv_kms, fwhm_kms, ccf_depth,
    and sb2_ratio (highest secondary CCF peak > 15 km/s away relative to primary).
    """
    # Select lines strictly inside spectrum with +/- 6 A margin
    in_band = (mask_waves > wave_air[0] + 8.0) & (mask_waves < wave_air[-1] - 8.0)
    lines = mask_waves[in_band]
    wts = mask_weights[in_band] if mask_weights is not None else np.ones(len(lines))
    if len(lines) < 5:
        return {"rv_kms": np.nan, "fwhm_kms": np.nan, "ccf_depth": 0.0, "sb2_ratio": 1.0, "n_ccf_lines": len(lines)}

    # Local continuum flatten locally per line window using upper percentiles
    v_grid = np.arange(v_min, v_max + 0.5 * v_step, v_step)
    ccf = np.zeros_like(v_grid)
    tot_w = 0.0
    for lam0, w in zip(lines, wts):
        i0 = np.searchsorted(wave_air, lam0 - 6.0)
        i1 = np.searchsorted(wave_air, lam0 + 6.0)
        if i1 - i0 < 20:
            continue
        wl = wave_air[i0:i1]
        fl = flux[i0:i1]
        cont = np.nanpercentile(fl, 88.0)
        if not (np.isfinite(cont) and cont > 0):
            continue
        fn = np.clip(fl / cont, 0.0, 1.3)
        # Shift line wavelength by +v/c -> observed lambda = lam0 * (1 + v/c)
        w_shifted = lam0 * (1.0 + v_grid / C_KMS)
        interp_f = np.interp(w_shifted, wl, fn, left=1.0, right=1.0)
        ccf += w * (1.0 - interp_f)
        tot_w += w

    if tot_w <= 0:
        return {"rv_kms": np.nan, "fwhm_kms": np.nan, "ccf_depth": 0.0, "sb2_ratio": 1.0, "n_ccf_lines": 0}
    ccf /= tot_w
    ccf -= np.median(ccf)

    idx_pk = int(np.argmax(ccf))
    v_pk = float(v_grid[idx_pk])
    pk_val = float(ccf[idx_pk])
    if pk_val <= 0:
        return {"rv_kms": v_pk, "fwhm_kms": np.nan, "ccf_depth": pk_val, "sb2_ratio": 1.0, "n_ccf_lines": int(len(lines))}

    # Refine peak with Gaussian fit in +/- 12 km/s
    fit_m = np.abs(v_grid - v_pk) <= 12.0
    rv_fit, fwhm = v_pk, np.nan
    try:
        def gauss(v, amp, v0, sig, c0):
            return c0 + amp * np.exp(-0.5 * ((v - v0) / sig) ** 2)
        p0 = [pk_val, v_pk, 3.5, 0.0]
        popt, _ = curve_fit(gauss, v_grid[fit_m], ccf[fit_m], p0=p0, maxfev=1000)
        if abs(popt[1] - v_pk) < 5.0 and 0.5 < abs(popt[2]) < 30.0:
            rv_fit = float(popt[1])
            fwhm = float(2.35482 * abs(popt[2]))
    except (RuntimeError, ValueError):
        pass

    # Check secondary peak (SB2 diagnostic) > 15 km/s from primary
    far = np.abs(v_grid - rv_fit) > 15.0
    sb2_ratio = float(np.max(ccf[far]) / pk_val) if np.any(far) else 0.0
    return {
        "rv_kms": rv_fit,
        "fwhm_kms": fwhm,
        "ccf_depth": pk_val,
        "sb2_ratio": sb2_ratio,
        "n_ccf_lines": int(len(lines)),
    }


def coadd_star_spectra(
    dp_ids: list[str],
    instrument: str,
    mask_waves: np.ndarray,
    mask_weights: np.ndarray | None = None,
    max_exp: int = 12,
    expected_rv_gaia: float | None = None,
) -> list[dict]:
    """
    Download up to max_exp highest-SNR exposures for a star, RV-shift each exposure
    to exact stellar rest frame (auto-handling TOPOCENT vs BARYCENT!), group by
    wavelength band (for UVES blue vs red arms!), and co-add with SNR^2 weights.
    """
    loaded = []
    for dp in dp_ids[:max_exp]:
        sp = load_eso_1d_spectrum(dp, instrument)
        ccf = measure_rv_ccf(sp["wave_air"], sp["flux"], mask_waves, mask_weights)
        if not np.isfinite(ccf["rv_kms"]) or ccf["ccf_depth"] < 0.02:
            continue
        sp.update(ccf)
        # Shift to rest frame: wave_rest = wave_obs / (1 + rv/c)
        sp["wave_rest"] = sp["wave_air"] / (1.0 + sp["rv_kms"] / C_KMS)
        loaded.append(sp)

    if not loaded:
        return []

    # Group by wavelength band overlap (e.g. UVES blue ~3040-3915 vs red ~4725-6835 vs red860 ~6700-10000)
    bands: list[list[dict]] = []
    for sp in loaded:
        w0, w1 = float(sp["wave_rest"][0]), float(sp["wave_rest"][-1])
        placed = False
        for grp in bands:
            gw0 = float(grp[0]["wave_rest"][0])
            gw1 = float(grp[0]["wave_rest"][-1])
            overlap = min(w1, gw1) - max(w0, gw0)
            if overlap > 0.65 * min(w1 - w0, gw1 - gw0):
                grp.append(sp)
                placed = True
                break
        if not placed:
            bands.append([sp])

    results = []
    for grp in bands:
        # Use highest-SNR exposure's wavelength grid in overlap
        grp.sort(key=lambda x: x["snr_hdr"] if np.isfinite(x["snr_hdr"]) else 50.0, reverse=True)
        ref = grp[0]
        w_grid = ref["wave_rest"]
        if len(grp) == 1:
            results.append({
                "wave_rest": w_grid,
                "flux": ref["flux"],
                "n_exp": 1,
                "rv_med": ref["rv_kms"],
                "fwhm_med": ref["fwhm_kms"],
                "sb2_max": ref["sb2_ratio"],
                "spec_res": ref["spec_res"],
                "snr_eff": ref["snr_hdr"],
                "dp_ids": [ref["dp_id"]],
            })
            continue

        # Normalize each spectrum roughly by median in 200 A chunks before inverse-var weighted sum
        # or scale globally by median flux so relative shape matches
        ref_med = np.nanmedian(ref["flux"])
        num = np.zeros_like(w_grid)
        den = np.zeros_like(w_grid)
        snr2_sum = 0.0
        for sp in grp:
            snr = sp["snr_hdr"] if (np.isfinite(sp["snr_hdr"]) and sp["snr_hdr"] > 0) else 50.0
            wt = snr ** 2
            f_interp = np.interp(w_grid, sp["wave_rest"], sp["flux"], left=np.nan, right=np.nan)
            valid = np.isfinite(f_interp) & (f_interp > 0)
            # Smooth ratio scaling to handle airmass/blaze slope differences across nights
            scale = ref_med / max(np.nanmedian(f_interp[valid]), 1e-30)
            num[valid] += wt * f_interp[valid] * scale
            den[valid] += wt
            snr2_sum += wt
        ok = den > 0
        results.append({
            "wave_rest": w_grid[ok],
            "flux": (num[ok] / den[ok]),
            "n_exp": len(grp),
            "rv_med": float(np.nanmedian([x["rv_kms"] for x in grp])),
            "fwhm_med": float(np.nanmedian([x["fwhm_kms"] for x in grp])),
            "sb2_max": float(np.nanmax([x["sb2_ratio"] for x in grp])),
            "spec_res": ref["spec_res"],
            "snr_eff": float(np.sqrt(snr2_sum)),
            "dp_ids": [x["dp_id"] for x in grp],
        })
    return results


def measure_twin_pair_lines(
    spec_A: dict,
    spec_B: dict,
    linelist: pd.DataFrame,
    half_win_cont: float = 2.8,
) -> pd.DataFrame:
    """
    Measure line-by-line EWs, central depths, continuum SNR, and fit quality identically
    across Twin A and Twin B using a twin-synchronized local continuum mask with
    fixed unit continuum (b0 = 1.0) in the line core to avoid b0-sigma degeneracy.
    """
    wA, fA = spec_A["wave_rest"], spec_A["flux"]
    wB, fB = spec_B["wave_rest"], spec_B["flux"]
    w_min = max(float(wA[0]), float(wB[0])) + 3.5
    w_max = min(float(wA[-1]), float(wB[-1])) - 3.5

    sub_lines = linelist[(linelist["wave"] >= w_min) & (linelist["wave"] <= w_max)].copy()
    if len(sub_lines) == 0:
        return pd.DataFrame()
    all_w = linelist["wave"].to_numpy()

    # Typical instrumental FWHM in A at 5500 A:
    r_eff = min(spec_A.get("spec_res", 60000.0) or 60000.0, spec_B.get("spec_res", 60000.0) or 60000.0)
    fwhm_kms = float(np.nanmedian([spec_A.get("fwhm_med", 7.0), spec_B.get("fwhm_med", 7.0)]))
    if not np.isfinite(fwhm_kms) or fwhm_kms < 4.0:
        fwhm_kms = max(7.0, C_KMS / r_eff * 1.4)
    # Typical stellar line sigma in km/s (~3-4 km/s) -> in A at lam0:
    sig_kms_est = fwhm_kms / 2.35482

    rows = []
    for r in sub_lines.itertuples():
        lam0 = float(r.wave)
        hw = 4.5 if (7770.0 < lam0 < 7777.0) else half_win_cont
        iA0 = np.searchsorted(wA, lam0 - hw)
        iA1 = np.searchsorted(wA, lam0 + hw)
        if iA1 - iA0 < 25:
            continue
        wl = wA[iA0:iA1]
        yA_raw = fA[iA0:iA1]
        yB_raw = np.interp(wl, wB, fB, left=np.nan, right=np.nan)
        if np.any(~np.isfinite(yB_raw)) or np.any(yA_raw <= 0) or np.any(yB_raw <= 0):
            continue

        # Initial rough scaling to same level for joint continuum pixel selection
        mA0 = np.nanpercentile(yA_raw, 90.0)
        mB0 = np.nanpercentile(yB_raw, 90.0)
        if mA0 <= 0 or mB0 <= 0:
            continue
        rA = yA_raw / mA0
        rB = yB_raw / mB0
        joint = 0.5 * (rA + rB)

        # Exclude target core AND any adjacent curated line cores (critical for O I 7771-7775 triplet)
        sig_A_est = max(0.035, lam0 * sig_kms_est / C_KMS)
        core_excl = max(0.32, 4.0 * sig_A_est)
        near = all_w[(all_w > lam0 - hw) & (all_w < lam0 + hw)]
        cont_mask = np.abs(wl - lam0) > core_excl
        for nl in near:
            if abs(nl - lam0) > 0.1:
                cont_mask &= (np.abs(wl - nl) > max(0.35, 4.0 * sig_A_est))
        if np.sum(cont_mask) < 12:
            continue

        # Iterative asymmetric upper-envelope sigma clipping on JOINT continuum pixels
        cm = cont_mask.copy()
        dx = wl - lam0
        for _ in range(4):
            if np.sum(cm) < 8:
                break
            coef = np.polyfit(dx[cm], joint[cm], 1)
            pred = np.polyval(coef, dx)
            resid = joint - pred
            sig_c = 1.4826 * np.median(np.abs(resid[cm] - np.median(resid[cm])))
            sig_c = max(sig_c, 0.002)
            cm = cont_mask & (resid > -1.2 * sig_c) & (resid < 3.0 * sig_c)

        if np.sum(cm) < 8:
            thr = np.percentile(joint[cont_mask], 65.0)
            cm = cont_mask & (joint >= thr)

        # Fit identical-pixel linear continuum separately to yA_raw and yB_raw and pin median(cm)=1.0
        cA = np.polyfit(dx[cm], yA_raw[cm], 1)
        cB = np.polyfit(dx[cm], yB_raw[cm], 1)
        contA = np.polyval(cA, dx)
        contB = np.polyval(cB, dx)
        if np.any(contA <= 0) or np.any(contB <= 0):
            continue
        nA = yA_raw / contA
        nB = yB_raw / contB
        medA = float(np.median(nA[cm]))
        medB = float(np.median(nB[cm]))
        if medA <= 0 or medB <= 0:
            continue
        nA /= medA
        nB /= medB

        # Estimate empirical continuum SNR per pixel on identical continuum pixels cm
        rmsA = float(np.std(nA[cm]))
        rmsB = float(np.std(nB[cm]))

        # Find exact local line center on mean profile (allowing tiny <= 0.05 A wavelength tweak)
        fit_hw = min(0.36, max(0.18, 3.2 * sig_A_est))
        fm = np.abs(dx) <= fit_hw
        if np.sum(fm) < 7:
            continue
        mean_n = 0.5 * (nA[fm] + nB[fm])
        mean_abs = 1.0 - mean_n
        sub_wl = wl[fm]

        def g_prof(w, d0, w0, sig, b0):
            return b0 - d0 * np.exp(-0.5 * ((w - w0) / sig) ** 2)

        def g_fixed(w, d0, w0, sig):
            return 1.0 - d0 * np.exp(-0.5 * ((w - w0) / sig) ** 2)

        idx_min = int(np.argmax(mean_abs))
        w_init = float(sub_wl[idx_min])
        if abs(w_init - lam0) > 0.06:
            w_init = lam0

        # Joint line center & width check on mean profile first
        try:
            pm, _ = curve_fit(
                g_prof, sub_wl, mean_n,
                p0=[max(0.02, float(np.max(mean_abs))), w_init, sig_A_est, 1.0],
                bounds=([0.002, lam0 - 0.05, 0.018, 0.96], [0.98, lam0 + 0.05, 0.25, 1.04]),
                maxfev=1500,
            )
            w_cen, sig_mean = float(pm[1]), float(pm[2])
        except (RuntimeError, ValueError):
            continue

        # Fit Twin A and Twin B around w_cen with continuum pinned at b0 = 1.0 (zero b0-sigma degeneracy!)
        fit_hw2 = min(0.35, max(0.12, 2.8 * sig_mean))
        fm2 = np.abs(wl - w_cen) <= fit_hw2
        if np.sum(fm2) < 7:
            continue

        def fit_one(n_arr, rms_c):
            try:
                popt, _ = curve_fit(
                    g_fixed, wl[fm2], n_arr[fm2],
                    p0=[max(0.02, 1.0 - float(np.min(n_arr[fm2]))), w_cen, sig_mean],
                    bounds=([0.001, w_cen - 0.03, 0.55 * sig_mean], [0.99, w_cen + 0.03, 1.70 * sig_mean]),
                    maxfev=1500,
                )
                depth, wc, sg = popt
                ew_g = np.sqrt(2.0 * np.pi) * depth * sg * 1000.0  # mA
                # Direct numerical EW inside +/- 2.6 * sg relative to unit continuum 1.0
                dm = np.abs(wl - wc) <= 2.6 * sg
                ew_dir = float(_trapz(np.maximum(1.0 - n_arr[dm], 0.0), wl[dm])) * 1000.0
                model = g_fixed(wl[fm2], *popt)
                fit_rms = float(np.std(n_arr[fm2] - model))
                dx_pix = float(np.median(np.diff(wl)))
                fwhm_A = 2.35482 * sg
                ew_err_cayrel = 1.6 * np.sqrt(fwhm_A * dx_pix) * rms_c * 1000.0
                ew_err_cont = 2.0 * fwhm_A * (rms_c / np.sqrt(max(np.sum(cm), 4))) * 1000.0
                ew_err = float(np.hypot(ew_err_cayrel, ew_err_cont))
                return depth, wc, sg, ew_g, ew_dir, ew_err, fit_rms
            except (RuntimeError, ValueError):
                return None

        resA = fit_one(nA, rmsA)
        resB = fit_one(nB, rmsB)
        if resA is None or resB is None:
            continue

        dA, wcA, sgA, ewA, ewA_dir, e_ewA, frmsA = resA
        dB, wcB, sgB, ewB, ewB_dir, e_ewB, frmsB = resB

        rows.append({
            "wave": lam0,
            "ion": float(r.ion),
            "z": int(r.ion),
            "ion_stage": int(round((float(r.ion) - int(r.ion)) * 10)),
            "chi_ev": float(r.chi_ev),
            "loggf": float(r.loggf),
            "c6": float(getattr(r, "c6", 0.0) or 0.0),
            "w_cen": w_cen,
            "ew_A": ewA,
            "ew_B": ewB,
            "ew_A_dir": ewA_dir,
            "ew_B_dir": ewB_dir,
            "e_ew_A": e_ewA,
            "e_ew_B": e_ewB,
            "depth_A": dA,
            "depth_B": dB,
            "sig_A": sgA,
            "sig_B": sgB,
            "rms_cont_A": rmsA,
            "rms_cont_B": rmsB,
            "fit_rms_A": frmsA,
            "fit_rms_B": frmsB,
            "n_cont_pix": int(np.sum(cm)),
        })

    return pd.DataFrame(rows)


def measure_li_doublet_pair(spec_A: dict, spec_B: dict) -> dict | None:
    """
    Twin-synchronized local continuum normalization and 2-component Gaussian deblending
    (Fe I 6707.44 + Li I 6707.76/6707.91 doublet) for clean differential Li I EWs.
    """
    wA, fA = spec_A["wave_rest"], spec_A["flux"]
    wB, fB = spec_B["wave_rest"], spec_B["flux"]
    if wA[0] > 6701.5 or wA[-1] < 6714.0 or wB[0] > 6701.5 or wB[-1] < 6714.0:
        return None
    i0 = np.searchsorted(wA, 6701.8)
    i1 = np.searchsorted(wA, 6713.2)
    if i1 - i0 < 40:
        return None
    wl = wA[i0:i1]
    yA = fA[i0:i1]
    yB = np.interp(wl, wB, fB, left=np.nan, right=np.nan)
    if np.any(~np.isfinite(yB)) or np.any(yA <= 0) or np.any(yB <= 0):
        return None

    mA0, mB0 = np.nanpercentile(yA, 90.0), np.nanpercentile(yB, 90.0)
    if mA0 <= 0 or mB0 <= 0:
        return None
    joint = 0.5 * (yA / mA0 + yB / mB0)

    excl = (
        ((wl > 6703.15) & (wl < 6704.05))
        | ((wl > 6704.70) & (wl < 6705.55))
        | ((wl > 6706.95) & (wl < 6708.55))
        | ((wl > 6709.85) & (wl < 6710.75))
    )
    cont_mask = ~excl
    if np.sum(cont_mask) < 15:
        return None
    cm = cont_mask.copy()
    dx = wl - 6707.82
    for _ in range(4):
        if np.sum(cm) < 10:
            break
        coef = np.polyfit(dx[cm], joint[cm], 1)
        resid = joint - np.polyval(coef, dx)
        sig_c = max(1.4826 * np.median(np.abs(resid[cm] - np.median(resid[cm]))), 0.002)
        cm = cont_mask & (resid > -1.2 * sig_c) & (resid < 3.0 * sig_c)
    if np.sum(cm) < 10:
        thr = np.percentile(joint[cont_mask], 65.0)
        cm = cont_mask & (joint >= thr)

    contA = np.polyval(np.polyfit(dx[cm], yA[cm], 1), dx)
    contB = np.polyval(np.polyfit(dx[cm], yB[cm], 1), dx)
    nA = yA / contA
    nB = yB / contB
    rmsA = float(np.std(nA[cm]))
    rmsB = float(np.std(nB[cm]))
    dx_pix = float(np.median(np.diff(wl)))

    # Typical line sigma from instrument FWHM
    fwhm_kms = float(np.nanmedian([spec_A.get("fwhm_med", 7.0), spec_B.get("fwhm_med", 7.0)]))
    if not np.isfinite(fwhm_kms) or fwhm_kms < 4.0:
        fwhm_kms = 7.5
    sig0 = max(0.055, 6707.8 * (fwhm_kms / 2.35482) / C_KMS)

    fm = (wl >= 6707.05) & (wl <= 6708.45)
    w_fm = wl[fm]
    if len(w_fm) < 12:
        return None

    def model_fe_li(w, b0, d_fe, w_fe, s_fe, d_li, w_li, s_li):
        return (
            b0
            - d_fe * np.exp(-0.5 * ((w - w_fe) / s_fe) ** 2)
            - d_li * np.exp(-0.5 * ((w - w_li) / s_li) ** 2)
        )

    def fit_li_one(n_arr, rms_c):
        # Measure direct integral cleanly redward of Fe I 6707.44 in [6707.58, 6708.16]
        b_loc = float(np.median(n_arr[cm]))
        dm = (wl >= 6707.58) & (wl <= 6708.16)
        ew_dir = float(_trapz(np.maximum(b_loc - n_arr[dm], 0.0), wl[dm])) * 1000.0
        ew_net_signed = float(_trapz(b_loc - n_arr[dm], wl[dm])) * 1000.0
        e_ew = float(np.hypot(1.6 * np.sqrt(0.24 * dx_pix) * rms_c, 2.0 * 0.24 * rms_c / np.sqrt(max(np.sum(cm), 8))) * 1000.0)
        try:
            popt, _ = curve_fit(
                model_fe_li, w_fm, n_arr[fm],
                p0=[1.0, 0.03, 6707.44, sig0, max(0.01, b_loc - float(np.min(n_arr[dm]))), 6707.82, max(sig0, 0.075)],
                bounds=(
                    [0.97, 0.0, 6707.38, 0.5 * sig0, 0.0, 6707.72, 0.65 * sig0],
                    [1.03, 0.25, 6707.50, 1.8 * sig0, 0.90, 6707.92, max(0.20, 2.4 * sig0)],
                ),
                maxfev=3000,
            )
            ew_fit = float(np.sqrt(2.0 * np.pi) * popt[4] * popt[6] * 1000.0)
            depth_li = float(popt[4])
        except (RuntimeError, ValueError):
            ew_fit = max(ew_net_signed, 0.0)
            depth_li = max(b_loc - float(np.min(n_arr[dm])), 0.0)
        return ew_fit, ew_dir, ew_net_signed, e_ew, depth_li

    fA_r = fit_li_one(nA, rmsA)
    fB_r = fit_li_one(nB, rmsB)
    return {
        "ew_li_A": fA_r[0], "ew_li_B": fB_r[0],
        "ew_li_A_dir": fA_r[1], "ew_li_B_dir": fB_r[1],
        "ew_li_A_net": fA_r[2], "ew_li_B_net": fB_r[2],
        "e_ew_li_A": fA_r[3], "e_ew_li_B": fB_r[3],
        "depth_li_A": fA_r[4], "depth_li_B": fB_r[4],
        "rms_cont_li_A": rmsA, "rms_cont_li_B": rmsB,
        "wl_li": wl, "nA_li": nA, "nB_li": nB,
    }


def measure_be_pair(spec_A: dict, spec_B: dict) -> dict | None:
    """
    Twin-synchronized UVES-Blue Be II 3131.066 A differential line measurement.
    """
    wA, fA = spec_A["wave_rest"], spec_A["flux"]
    wB, fB = spec_B["wave_rest"], spec_B["flux"]
    if wA[0] > 3128.0 or wA[-1] < 3134.0 or wB[0] > 3128.0 or wB[-1] < 3134.0:
        return None
    i0 = np.searchsorted(wA, 3128.8)
    i1 = np.searchsorted(wA, 3133.2)
    if i1 - i0 < 40:
        return None
    wl = wA[i0:i1]
    yA = fA[i0:i1]
    yB = np.interp(wl, wB, fB, left=np.nan, right=np.nan)
    if np.any(~np.isfinite(yB)) or np.any(yA <= 0) or np.any(yB <= 0):
        return None

    mA0, mB0 = np.nanpercentile(yA, 96.0), np.nanpercentile(yB, 96.0)
    if mA0 <= 0 or mB0 <= 0:
        return None
    joint = 0.5 * (yA / mA0 + yB / mB0)
    # Near-UV Be pseudo-continuum high points outside Be II 3130.42 & 3131.07
    cont_mask = (wl < 3130.1) | ((wl > 3131.45) & (wl < 3132.4))
    if np.sum(cont_mask) < 8:
        return None
    thr = np.percentile(joint[cont_mask], 82.0)
    cm = cont_mask & (joint >= thr)
    if np.sum(cm) < 5:
        cm = cont_mask
    dx = wl - 3131.07
    contA = np.polyval(np.polyfit(dx[cm], yA[cm], 1), dx)
    contB = np.polyval(np.polyfit(dx[cm], yB[cm], 1), dx)
    nA = yA / contA
    nB = yB / contB
    rmsA = float(np.std(nA[cm]))
    rmsB = float(np.std(nB[cm]))
    dx_pix = float(np.median(np.diff(wl)))

    # Integrate differential residual directly inside Be II 3131.066 A [3130.92, 3131.22]
    bm = (wl >= 3130.91) & (wl <= 3131.23)
    if np.sum(bm) < 5:
        return None
    ew_be_A = float(_trapz(np.maximum(1.0 - nA[bm], 0.0), wl[bm])) * 1000.0
    ew_be_B = float(_trapz(np.maximum(1.0 - nB[bm], 0.0), wl[bm])) * 1000.0
    depth_be_A = float(1.0 - np.min(nA[bm]))
    depth_be_B = float(1.0 - np.min(nB[bm]))
    # Differential pixel-sum excess A - B directly inside [3130.91, 3131.23] (cancels weak blend equally)
    dew_A_minus_B = float(_trapz(nB[bm] - nA[bm], wl[bm])) * 1000.0
    # Use differential flux scatter outside Be core (e.g. > 3131.55) to avoid pseudo-continuum line slope inflating sigma!
    diff_out = (wl >= 3131.45) & (wl <= 3132.25)
    sig_pair_pix = float(np.std(nB[diff_out] - nA[diff_out])) if np.sum(diff_out) >= 10 else float(np.hypot(rmsA, rmsB))
    sig_pair_pix = min(max(sig_pair_pix, 0.002), 0.035)
    e_dew = float(np.hypot(1.6 * np.sqrt(0.22 * dx_pix) * sig_pair_pix, 0.15 * sig_pair_pix) * 1000.0)
    return {
        "ew_be3131_A": ew_be_A,
        "ew_be3131_B": ew_be_B,
        "dew_be3131_A_minus_B": dew_A_minus_B,
        "e_dew_be3131": e_dew,
        "depth_be3131_A": depth_be_A,
        "depth_be3131_B": depth_be_B,
        "wl_be": wl, "nA_be": nA, "nB_be": nB,
    }
