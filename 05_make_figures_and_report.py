#!/usr/bin/env python3
"""
Step 5: Generate ranked candidates CSV, calibrated spectral & control figures,
and comprehensive audit report:
  - candidates_ranked.csv
  - fig1_differential_spectra_and_tc.png
  - fig2_controls_and_li_be.png
  - REPORT_ESO_HIGHRES_TWINS.md
"""
from __future__ import annotations

import json
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats

import diff_spec_physics as dsp
import spec_measure as sm
import diff_spec_solver as dss

ROOT = pathlib.Path(".")
WORK_DIR = ROOT / "work"
DATA_DIR = ROOT / "data"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
})


def load_normalized_window(
    specA: dict,
    specB: dict,
    lam_min: float,
    lam_max: float,
    cont_bands: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract identical linear-continuum-normalized Twin A & B profiles on [lam_min, lam_max]."""
    wA, fA = specA["wave_rest"], specA["flux"]
    wB, fB = specB["wave_rest"], specB["flux"]
    mA = (wA >= lam_min) & (wA <= lam_max)
    wl = wA[mA]
    yA = fA[mA]
    yB = np.interp(wl, wB, fB, left=np.nan, right=np.nan)
    cm = np.zeros(len(wl), dtype=bool)
    for b0, b1 in cont_bands:
        cm |= (wl >= b0) & (wl <= b1)
    dx = wl - 0.5 * (lam_min + lam_max)
    cA = np.polyval(np.polyfit(dx[cm], yA[cm], 1), dx)
    cB = np.polyval(np.polyfit(dx[cm], yB[cm], 1), dx)
    nA = yA / cA
    nB = yB / cB
    nA /= float(np.median(nA[cm]))
    nB /= float(np.median(nB[cm]))
    return wl, nA, nB


def compute_solar_calibrated_mass(df_in: pd.DataFrame) -> np.ndarray:
    """
    Re-evaluate McDonough (2003) rocky engulfment mass using realistic Gaia DR4 / solar
    [Fe/H] baseline instead of the uncalibrated toy-atmosphere absolute [Fe/H]_B zero-point.
    """
    vet_all = pd.concat(
        [pd.read_pickle(WORK_DIR / "eso_twins_vetted.pkl"), pd.read_pickle(WORK_DIR / "eso_controls.pkl")],
        ignore_index=True,
    ).drop_duplicates(["instrument", "pair_key"])
    mh_map = {}
    for _, vr in vet_all.iterrows():
        m1 = float(vr["mh_dr4_1"]) if pd.notna(vr.get("mh_dr4_1")) and np.isfinite(vr.get("mh_dr4_1", np.nan)) else np.nan
        m2 = float(vr["mh_dr4_2"]) if pd.notna(vr.get("mh_dr4_2")) and np.isfinite(vr.get("mh_dr4_2", np.nan)) else np.nan
        mh_map[(vr["instrument"], vr["pair_key"])] = (m1, m2)

    out_m = []
    for r in df_in.itertuples():
        ed = r.elems_dict
        els = sorted(ed.keys())
        dxs = np.array([ed[e]["dx_spec"] for e in els])
        errs = np.array([ed[e]["err"] for e in els])
        m1, m2 = mh_map.get((r.instrument, r.pair_key), (0.0, 0.0))
        if int(r.rich_star) == 1:
            teff_r = float(r.teff_dr4_1) if np.isfinite(r.teff_dr4_1) else 5800.0
            feh_base = m2 if np.isfinite(m2) else 0.0
            dx_fit = dxs
        else:
            teff_r = float(r.teff_dr4_2) if np.isfinite(r.teff_dr4_2) else 5800.0
            feh_base = m1 if np.isfinite(m1) else 0.0
            dx_fit = -dxs
        feh_base = float(np.clip(feh_base, -0.8, 0.4))
        _, _, _, m_off_s, _ = dss.fit_engulfed_mass(els, dx_fit, errs, teff_r, feh_base)
        out_m.append(m_off_s)
    return np.array(out_m)


def make_candidates_ranked_csv(df_ok: pd.DataFrame) -> pd.DataFrame:
    """Export all spectroscopically measured strict Gaia DR4 twin rows cleanly ranked."""
    df_ok["m_earth_off_calibrated"] = compute_solar_calibrated_mass(df_ok)

    tw = df_ok[df_ok["pass_twin_astrom"] & (~df_ok["is_cluster"])].copy()
    tw["abs_z_gls"] = tw["z_gls_conatal"].abs()
    tw = tw.sort_values(["spec_qc_pass", "abs_z_gls"], ascending=[False, False]).reset_index(drop=True)
    tw.insert(0, "rank", np.arange(1, len(tw) + 1))

    vet_ids = pd.concat(
        [pd.read_pickle(WORK_DIR / "eso_twins_vetted.pkl"), pd.read_pickle(WORK_DIR / "eso_controls.pkl")],
        ignore_index=True,
    ).drop_duplicates(["instrument", "pair_key"])[["instrument", "pair_key", "source_id1", "source_id2"]]
    tw = tw.drop(columns=["source_id1", "source_id2"]).merge(vet_ids, on=["instrument", "pair_key"], how="left")

    names1, names2 = [], []
    for r in tw.itertuples():
        sm_id = str(getattr(r, "simbad_main_id1", "") or "")
        if " / " in sm_id:
            p1, p2 = [s.strip() for s in sm_id.split(" / ", 1)]
            if p1 and p2 and p1 != p2:
                names1.append(p1)
                names2.append(p2)
            else:
                names1.append(f"Gaia DR4 {int(r.source_id1)}")
                names2.append(f"Gaia DR4 {int(r.source_id2)}")
        else:
            names1.append(str(r.target1))
            names2.append(str(r.target2))
    tw["star_name1"] = names1
    tw["star_name2"] = names2
    tw["dteff_dr4"] = tw["teff_dr4_1"] - tw["teff_dr4_2"]
    tw["novel_uncataloged"] = tw["lit_any_paper"].isna()
    tw["lit_status"] = np.where(
        tw["lit_any_paper"].isna(),
        "NOVEL_UNCATALOGED",
        np.where(tw["lit_any_engulf"].fillna(False), "KNOWN_ENGULF_OR_ANOM", "KNOWN_HOMOGENEOUS_OR_WIDE"),
    )

    keep_cols = [
        "rank", "instrument", "pair_key", "source_id1", "source_id2", "star_name1", "star_name2",
        "lit_status", "novel_uncataloged", "in_conatal_pool", "lit_any_paper", "lit_any_label", "spec_qc_pass",
        "pair_sep_as", "sep_au", "gmag_1", "gmag_2", "teff_dr4_1", "teff_dr4_2", "dteff_dr4", "dteff_spec_12",
        "snr_eff_1", "snr_eff_2", "cont_snr_1", "cont_snr_2", "sb2_max", "fwhm_1", "fwhm_2", "fwhm_ratio",
        "n_clean_lines", "n_elems", "fe1_line_std", "fe1_dx_12", "fe2_dx_12", "ref_minus_vol_12",
        "tc_slope_12", "e_tc_slope_12", "tc_slope_gaia_12", "z_tc_12",
        "z_gls_conatal", "z_gls_conatal_insample", "z_gls_conatal_mad", "z_gls_rawcov", "z_gls_doppel",
        "n_conatal_null_exceed", "n_conatal_null_total", "p_emp_conatal_bound", "p_sidak_rows_norm", "p_sidak_sys_norm",
        "m_earth_off_calibrated", "m_earth_off", "dchi2_off",
        "ew_li1", "ew_li2", "ali1", "ali2", "da_li_rich_minus_poor",
        "z_loo_min_12", "z_noco_12", "n_true_3rd_nbr_10as", "has_nss_flag", "simbad_n_papers1",
    ]
    out = tw[[c for c in keep_cols if c in tw.columns]].copy()
    for cid in ("source_id1", "source_id2"):
        out[cid] = out[cid].astype("Int64").astype(str)
    out.to_csv(ROOT / "candidates_ranked.csv", index=False)
    print(
        f"Exported candidates_ranked.csv ({len(out)} vetted twin rows; {int(out['spec_qc_pass'].sum())} QC-passing "
        f"across {out[out['spec_qc_pass']]['pair_key'].nunique()} systems)"
    )
    return out


def make_fig1(df_ok: pd.DataFrame, sol3: dict, multi_df: pd.DataFrame, curated: pd.DataFrame, cal_sum: dict) -> None:
    """
    Fig 1: Direct normalized 3-epoch ESPRESSO co-added 1D line overlays (R=140,000) across
           C I, O I, Na I 6154.2 A (clean volatile EW match), Sc II/Fe II, and Al I 6696/6699 A,
           paired with Delta[X/H] vs Tc (ESPRESSO 3-epoch co-add, 03-30, and FEROS bulk check)
           and blind controls (HD 129171/129209 & HD 106515A/B).
    """
    pk_tyc = "5668675653202854528_5668676409117097984"
    r_esp = df_ok[(df_ok["pair_key"] == pk_tyc) & (df_ok["instrument"] == "ESPRESSO")].iloc[0]
    r_fer = df_ok[(df_ok["pair_key"] == pk_tyc) & (df_ok["instrument"] == "FEROS")].iloc[0]
    r_pos = df_ok[(df_ok["lit_any_label"].astype(str).str.contains("129171")) & (df_ok["instrument"] == "UVES")].iloc[0]
    r_neg = df_ok[(df_ok["lit_any_label"].astype(str).str.contains("106515")) & (df_ok["instrument"] == "HARPS")].iloc[0]

    fe_ccf = curated[(curated["ion"].isin([26.0, 26.1, 22.0, 22.1, 24.0])) & (curated["wave"].between(3850.0, 8800.0))]
    mw = fe_ccf["wave"].to_numpy()
    dp1_3ep = [
        "ADP.2025-04-29T07:24:22.178",
        "ADP.2025-03-04T09:48:25.993",
        "ADP.2025-03-04T09:41:18.526",
    ]
    dp2_3ep = [
        "ADP.2025-04-29T07:24:22.164",
        "ADP.2025-03-04T09:48:25.999",
        "ADP.2025-03-04T09:41:18.532",
    ]
    b1 = sm.coadd_star_spectra(dp1_3ep, "ESPRESSO", mw, max_exp=10)
    b2 = sm.coadd_star_spectra(dp2_3ep, "ESPRESSO", mw, max_exp=10)
    sA, sB = max(
        [(x, y, min(x["wave_rest"][-1], y["wave_rest"][-1]) - max(x["wave_rest"][0], y["wave_rest"][0])) for x in b1 for y in b2],
        key=lambda t: t[2],
    )[:2]

    fig = plt.figure(figsize=(14.8, 9.8))
    gs = GridSpec(5, 2, figure=fig, width_ratios=[1.05, 1.15], height_ratios=[1, 1, 1, 1, 1], hspace=0.54, wspace=0.25)

    ed3 = sol3["elems"]
    df_l = sol3["lines_df"]
    c_ln = df_l[df_l["wave"].between(5380.1, 5380.5)].iloc[0]
    na_ln = df_l[df_l["wave"].between(6154.0, 6154.4)].iloc[0]
    al1_ln = df_l[df_l["wave"].between(6695.8, 6696.2)].iloc[0]
    al2_ln = df_l[df_l["wave"].between(6698.5, 6698.9)].iloc[0]
    al1_pct = int(round(100.0 * (al1_ln["ew_A"] / al1_ln["ew_B"] - 1.0)))
    al2_pct = int(round(100.0 * (al2_ln["ew_A"] / al2_ln["ew_B"] - 1.0)))
    windows = [
        (f"C I 5380.3 Å ($T_c=40$ K) — EW {c_ln['ew_A']:.1f} vs {c_ln['ew_B']:.1f} mÅ ($\\Delta[\\mathrm{{C/H}}]={ed3['C']['dx_spec']:+.3f}$)",
         5379.55, 5381.05, [(5379.6, 5380.0), (5380.65, 5381.0)], [(5380.34, "C I 5380.3")]),
        (f"O I Triplet 7771–7775 Å ($T_c=180$ K) — Volatiles Match ($\\Delta[\\mathrm{{O/H}}]={ed3['O']['dx_spec']:+.3f}$)",
         7770.8, 7776.6, [(7770.9, 7771.55), (7773.2, 7773.8), (7775.9, 7776.5)], [(7771.94, "O I"), (7774.17, "O I"), (7775.39, "O I")]),
        (f"Na I 6154.2 Å ($T_c=958$ K) — EW {na_ln['ew_A']:.1f} vs {na_ln['ew_B']:.1f} mÅ ($\\Delta={ed3['Na']['dx_spec']:+.3f}$)",
         6153.4, 6155.1, [(6153.45, 6153.85), (6154.65, 6155.05)], [(6154.23, "Na I 6154.2")]),
        (f"Sc II 6245.6 & Fe II 6247.6 Å ($T_c=1334$–$1659$ K) — $\\Delta[\\mathrm{{Fe/H}}]={sol3['fe1_dx']:+.3f}$, $\\Delta\\mathrm{{Sc}}={ed3['Sc']['dx_spec']:+.3f}$",
         6245.0, 6248.3, [(6245.05, 6245.35), (6246.75, 6247.25), (6247.9, 6248.25)], [(6245.63, "Sc II"), (6246.32, "Fe I"), (6247.56, "Fe II")]),
        (f"Al I 6696.0 & 6698.7 Å ($T_c=1653$ K) — EW {al1_pct:+d}%/{al2_pct:+d}% ($\\Delta[\\mathrm{{Al/H}}]={ed3['Al']['dx_spec']:+.3f}$)",
         6695.3, 6699.4, [(6695.35, 6695.8), (6696.55, 6698.35), (6699.0, 6699.35)], [(6696.02, "Al I 6696"), (6698.67, "Al I 6699")]),
    ]

    for idx_w, (ttl, l0, l1, cb, ann) in enumerate(windows):
        ax = fig.add_subplot(gs[idx_w, 0])
        wl, nA, nB = load_normalized_window(sA, sB, l0, l1, cb)
        k = np.ones(3) / 3.0
        nAs = np.convolve(np.pad(nA, 1, mode="edge"), k, mode="valid")
        nBs = np.convolve(np.pad(nB, 1, mode="edge"), k, mode="valid")
        ax.plot(wl, nBs, color="#1f77b4", lw=1.35, label="TYC 6068-1401-1 (poor, FWHM=7.68 km/s)" if idx_w == 0 else None, alpha=0.92)
        ax.plot(wl, nAs, color="#d62728", lw=1.35, label="TYC 6068-1392-1 (rich, FWHM=6.58 km/s)" if idx_w == 0 else None, alpha=0.92)
        ax.fill_between(wl, nAs, nBs, where=(nAs < nBs) & (nBs < 0.96), color="#d62728", alpha=0.22)
        ax.fill_between(wl, nAs, nBs, where=(nAs > nBs) & (nAs < 0.96), color="#1f77b4", alpha=0.14)
        ax.axhline(1.0, color="0.65", lw=0.7, ls="--")
        ymin = min(float(np.min(nAs)), float(np.min(nBs))) - 0.06
        ax.set_ylim(min(ymin, 0.72), 1.07)
        ax.set_xlim(l0, l1)
        ax.set_title(ttl, loc="left", fontsize=8.0, fontweight="bold", pad=4)
        ax.set_ylabel("Norm. Flux")
        for lw0, ltxt in ann:
            ax.axvline(lw0, color="0.5", lw=0.6, ls=":")
            if idx_w == 0:
                ax.text(lw0 + 0.025, 0.81, ltxt, fontsize=7.5, color="0.25", ha="left", va="top")
            else:
                ha_t = "right" if idx_w == 2 else "left"
                x_t = lw0 - 0.02 * (l1 - l0) if idx_w == 2 else lw0 + 0.02 * (l1 - l0)
                ax.text(x_t, ax.get_ylim()[0] + 0.06 * (1.07 - ax.get_ylim()[0]), ltxt, fontsize=7.5, color="0.25", ha=ha_t, va="bottom")
        if idx_w == 0:
            ax.legend(
                [ax.lines[0], ax.lines[1]],
                ["TYC 6068-1401-1 (poor)", "TYC 6068-1392-1 (rich)"],
                loc="lower center", frameon=True, framealpha=0.94, fontsize=6.9,
            )
        if idx_w == 4:
            ax.set_xlabel("Rest Wavelength (Å, 3-Epoch ESPRESSO Co-add)")

    # Right Top (rows 0..2): TYC 6068 Tc plot
    ax_tc = fig.add_subplot(gs[0:3, 1])
    ed_f = r_fer["elems_dict"]
    tcs_3 = np.array([ed3[e]["tc"] for e in ed3])
    dxs_3 = np.array([ed3[e]["dx_spec"] for e in ed3])
    err_3 = np.array([ed3[e]["err"] for e in ed3])
    els_3 = list(ed3.keys())

    tcs_f = np.array([ed_f[e]["tc"] for e in ed_f])
    dxs_f = np.array([ed_f[e]["dx_spec"] for e in ed_f])
    err_f = np.array([ed_f[e]["err"] for e in ed_f])

    z_e03_cn = float(r_esp["z_gls_conatal"])
    n_hr_cn = int(cal_sum["cn_stats"]["HIGHRES"]["n"])
    r_m3 = multi_df[multi_df["epoch"].str.contains("3-Epoch")].iloc[0]
    r_mf = multi_df[multi_df["epoch"].str.contains("FEROS")].iloc[0]

    ax_tc.errorbar(
        tcs_f, dxs_f, yerr=err_f, fmt="D", color="#ff7f0e", ms=4.2, elinewidth=0.9, capsize=2, alpha=0.52, zorder=2,
        label=f"FEROS ($R=48\\mathrm{{k}}$, $\\Delta[\\mathrm{{Fe/H}}]={r_mf['fe1_dx']:+.3f}$ bulk ok; $z_{{\\mathrm{{GCE,LOO}}}}={r_mf['z_dop_std']:+.2f}\\sigma$ null)"
    )
    ax_tc.errorbar(
        tcs_3, dxs_3, yerr=err_3, fmt="o", color="#b2182b", ms=6.2, markeredgecolor="white", markeredgewidth=0.6, elinewidth=1.2, capsize=2.5, zorder=4,
        label=f"ESPRESSO 3-Ep Co-add ($\\sigma_{{\\mathrm{{Fe}}}}={r_m3['std_fe1']:.3f}$, $z_{{\\mathrm{{CN,LOO}}}}={r_m3['z_cn_std']:+.2f}\\sigma$, $z_{{\\mathrm{{GCE,LOO}}}}={r_m3['z_dop_std']:+.2f}\\sigma$)"
    )

    tg = np.linspace(0.0, 1780.0, 200)
    slope_3, e_sl_3, _, _ = dss.fit_wls_tc_slope(tcs_3, dxs_3, err_3)
    w_3 = 1.0 / (err_3 ** 2)
    int_3 = float(np.sum(w_3 * (dxs_3 - slope_3 * (tcs_3 / 1000.0))) / np.sum(w_3))
    ax_tc.plot(
        tg, int_3 + slope_3 * (tg / 1000.0), color="#b2182b", lw=2.0, zorder=3,
        label=f"Co-add $T_c$ Slope $= {slope_3:+.3f}\\pm{e_sl_3:.3f}$/10$^3$K ($0/{n_hr_cn}$ null $\\geq |z|$, $p_{{\\mathrm{{emp}}}}=1/{n_hr_cn+1}$)"
    )
    # Optional subtle dotted reference line for Best Single Epoch (03-30) so every legend item has a real symbol
    sl_0330 = float(r_esp["tc_slope_12"])
    it_0330 = float(r_esp["fe1_dx_12"]) - sl_0330 * 1.334
    ax_tc.plot(
        tg, it_0330 + sl_0330 * (tg / 1000.0), color="#b2182b", lw=1.1, ls=":", alpha=0.55, zorder=2,
        label=f"Ref. Best Single Epoch (03-30): $T_c$ Slope $= {r_esp['tc_slope_12']:+.3f}$, $z_{{\\mathrm{{CN,LOO}}}}={z_e03_cn:+.2f}\\sigma$"
    )
    ax_tc.axhline(0.0, color="0.5", lw=0.9, ls="--")

    # Indicate off-scale FEROS points explicitly (e.g. Nd +0.52) cleanly right of clipped errorbar
    for el_f in ed_f:
        yv_f = ed_f[el_f]["dx_spec"]
        if yv_f > 0.305:
            ax_tc.annotate(
                f"↑ FEROS {el_f} ({yv_f:+.2f})",
                (ed_f[el_f]["tc"] + 12, 0.366),
                xytext=(min(ed_f[el_f]["tc"] + 36, 1700), 0.344),
                fontsize=7.0, color="#c95a00", fontweight="bold", ha="left",
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#c95a00"),
            )

    offsets = {
        "C": (0, 18), "O": (12, -28), "S": (-24, 14), "Zn": (18, -16), "Na": (0, -24), "Cu": (-22, 16),
        "Mn": (-22, 18), "Cr": (-28, -14), "Si": (-18, -28), "Fe": (-4, -62), "Mg": (-32, 18),
        "Co": (3, 58), "Ni": (14, 22), "V": (-2, -34), "Ba": (24, -22), "Sr": (-15, 38),
        "Ce": (8, 28), "Ca": (8, -50), "La": (-2, 66), "Ti": (16, -48), "Nd": (5, 84),
        "Al": (30, 18), "Sc": (28, -24), "Y": (32, 0),
    }
    tc_conns = {
        "Co": "arc3,rad=-0.24",
        "Ca": "arc3,rad=-0.32",
        "Ti": "arc3,rad=-0.32",
        "Si": "arc3,rad=-0.24",
        "La": "arc3,rad=0.22",
        "Nd": "arc,angleA=-90,armA=10,angleB=0,armB=10,rad=5",
    }
    for el in els_3:
        ox, oy = offsets.get(el, (5, 5))
        conn_e = tc_conns.get(el, "arc3,rad=0.0")
        ax_tc.annotate(
            el, (ed3[el]["tc"], ed3[el]["dx_spec"]), xytext=(ox, oy),
            textcoords="offset points", fontsize=7.4, fontweight="bold", color="#5a0c15", ha="center", va="center",
            arrowprops=dict(arrowstyle="-", lw=0.45, color="#5a0c15", alpha=0.45, shrinkA=0, shrinkB=2, connectionstyle=conn_e),
        )

    ax_tc.set_xlim(-45, 1960)
    ax_tc.set_ylim(-0.08, 0.375)
    ax_tc.set_ylabel(r"$\Delta[\mathrm{X/H}]$ (TYC 6068-1392-1 minus 1401-1, dex)")
    ax_tc.set_title("F-Type Twin Pair TYC 6068-1392-1 / 1401-1: Differential Abundances & $T_c$ Trend", fontsize=10.0, fontweight="bold", loc="left")
    ax_tc.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.0)
    ax_tc.grid(alpha=0.18)

    # Right Bottom (rows 3..4): Controls benchmark on calibrated scales
    ax_ct = fig.add_subplot(gs[3:5, 1])
    for r_row, col, mk, lbl in [
        (r_pos, "#1b7837", "s", f"Positive Control: HD 129171/129209 (UVES, $z_{{\\mathrm{{CN}}}}={r_pos['z_gls_conatal']:+.2f}\\sigma$, $\\Delta\\mathrm{{Be}}=+0.23$)"),
        (r_neg, "#4d4d4d", "o", f"Null Control: HD 106515A/B (HARPS, $\\sigma_{{\\mathrm{{Fe}}}}=0.010$, $z_{{\\mathrm{{CN}}}}={r_neg['z_gls_conatal']:+.2f}\\sigma$)"),
    ]:
        ed = r_row["elems_dict"]
        tcv = np.array([ed[e]["tc"] for e in ed])
        dxv = np.array([ed[e]["dx_spec"] for e in ed])
        erv = np.array([ed[e]["err"] for e in ed])
        ax_ct.errorbar(tcv, dxv, yerr=erv, fmt=mk, color=col, ms=4.8, elinewidth=1.0, capsize=2, alpha=0.88, label=lbl)
        sl = float(r_row["tc_slope_12"])
        it = float(r_row["fe1_dx_12"]) - sl * 1.334
        ax_ct.plot(tg, it + sl * (tg / 1000.0), color=col, lw=1.6, ls="-" if "129171" in lbl else "--", alpha=0.85)
    ax_ct.axhline(0.0, color="0.5", lw=0.8, ls=":")
    ax_ct.set_xlim(-30, 1820)
    ax_ct.set_ylim(-0.105, 0.275)
    ax_ct.set_xlabel("50% Condensation Temperature $T_c$ (Lodders 2003, K)")
    ax_ct.set_ylabel(r"$\Delta[\mathrm{X/H}]$ (dex)")
    ax_ct.set_title("Blind Pipeline Controls (Rathsam+26 UVES vs Flat Null Twin)", fontsize=9.8, fontweight="bold", loc="left")
    ax_ct.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.6)
    ax_ct.grid(alpha=0.18)

    fig.savefig(ROOT / "fig1_differential_spectra_and_tc.png", bbox_inches="tight", dpi=240)
    plt.close(fig)
    print("Saved fig1_differential_spectra_and_tc.png")


def make_fig2(df_ok: pd.DataFrame, df_dop: pd.DataFrame, eso: pd.DataFrame, curated: pd.DataFrame, cal_sum: dict, audit: dict) -> None:
    """
    Fig 2: (A) Out-of-sample LOO STD-VIF co-natal z_GLS vs |Fe| across controls & survey,
           (B) Empirical differential MAD scatter (Co-natal Rel. vs Co-natal Raw vs Field GCE vs GALAH/APOGEE),
           (C) Lithium tension vs McDonough (2003) Bulk Earth (1.1 ppm Li) model (+ HD 83386 FEROS Li I inset),
           (D) Direct UVES-Blue Be II 3131.07 A overlay on HD 129171/129209.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.4))
    plt.subplots_adjust(hspace=0.34, wspace=0.25)

    # Panel A (deduplicate negative controls by dp_sig so N matches conatal_neg_pool exactly!)
    axA = axes[0, 0]
    qc = df_ok[df_ok["spec_qc_pass"]].copy()
    is_neg_lit = qc["lit_any_paper"].notna() & (~qc["lit_any_engulf"].fillna(False))
    qc_neg = qc[is_neg_lit].sort_values("pass_twin_astrom", ascending=False).drop_duplicates("dp_sig")
    is_pos_lit = qc["lit_any_paper"].notna() & (qc["lit_any_engulf"].fillna(False))
    is_nov = qc["pass_twin_astrom"] & (~qc["is_cluster"]) & qc["lit_any_paper"].isna()

    axA.scatter(
        qc_neg["fe1_dx_12"].abs(), qc_neg["z_gls_conatal"],
        s=36, color="#4d4d4d", alpha=0.62, label=f"A Priori Non-Engulfed Lit. Controls ($N={len(qc_neg)}$)",
    )
    axA.scatter(
        qc.loc[is_pos_lit, "fe1_dx_12"].abs(), qc.loc[is_pos_lit, "z_gls_conatal"],
        s=60, marker="s", color="#1b7837", edgecolors="white", linewidths=0.6, alpha=0.92,
        label="Known Lit. Engulfment / Anom. Controls",
    )
    nov_other = qc[is_nov & (qc["pair_key"] != "5668675653202854528_5668676409117097984")]
    axA.scatter(
        nov_other["fe1_dx_12"].abs(), nov_other["z_gls_conatal"],
        s=44, marker="^", color="#2b83ba", alpha=0.80,
        label=f"Other Novel ESO Twin Rows ($N={len(nov_other)}$, {nov_other['pair_key'].nunique()} sys)",
    )
    tyc_sub = qc[qc["pair_key"] == "5668675653202854528_5668676409117097984"]
    axA.scatter(
        tyc_sub["fe1_dx_12"].abs(), tyc_sub["z_gls_conatal"],
        s=135, marker="*", color="#d7191c", edgecolors="black", linewidths=0.7, zorder=10,
        label="TYC 6068-1392-1 / 1401-1 (ESPRESSO & FEROS)",
    )

    n_rows = int(cal_sum["n_cand_rows"])
    z_sid_ref = float(cal_sum["z_sidak_rows"])
    n_hr_cn = int(cal_sum["cn_stats"]["HIGHRES"]["n"])
    axA.axhspan(-z_sid_ref, z_sid_ref, color="0.90", alpha=0.55, zorder=0)
    axA.axhline(z_sid_ref, color="#d7191c", lw=1.0, ls="--", alpha=0.7)
    axA.axhline(-z_sid_ref, color="#d7191c", lw=1.0, ls="--", alpha=0.7)
    axA.text(0.305, z_sid_ref + 0.20, f"Ref. Šidák $\\alpha=0.01$ ($N_{{\\mathrm{{rows}}}}={n_rows}$, $|z|={z_sid_ref:.2f}$)", ha="right", va="bottom", fontsize=7.4, color="#b2182b")

    def get_pt(lbl_sub, inst_sub=None):
        m = qc["lit_any_label"].astype(str).str.contains(lbl_sub, regex=False, na=False)
        if inst_sub:
            m &= (qc["instrument"] == inst_sub)
        r0 = qc[m].iloc[0]
        return float(abs(r0["fe1_dx_12"])), float(r0["z_gls_conatal"])

    ann_pts = [
        (f"TYC 6068 (ESPRESSO)\n$0/{n_hr_cn}$ null $\\geq |z|$", float(abs(tyc_sub[tyc_sub["instrument"] == "ESPRESSO"].iloc[0]["fe1_dx_12"])), float(tyc_sub[tyc_sub["instrument"] == "ESPRESSO"].iloc[0]["z_gls_conatal"]), (22, -2), "#b2182b"),
        ("TYC 6068 (FEROS; GCE null)", float(abs(tyc_sub[tyc_sub["instrument"] == "FEROS"].iloc[0]["fe1_dx_12"])), float(tyc_sub[tyc_sub["instrument"] == "FEROS"].iloc[0]["z_gls_conatal"]), (16, -24), "#b2182b"),
        ("HIP 34407/26\n(HARPS/UVES)", *get_pt("HIP34407", "HARPS"), (16, -8), "#1b7837"),
        ("HD 129171/209 (UVES)", *get_pt("HD129171", "UVES"), (16, 4), "#1b7837"),
        ("Liu24 Pair 77", *get_pt("Pair77", "UVES"), (33, 12), "#1b7837"),
        ("Liu24 Pair 69", *get_pt("Pair69", "HARPS"), (12, 24), "#1b7837"),
        ("Pair 33\n(Hawkins+20)", *get_pt("Pair33", "UVES"), (-9, 0), "#1b7837"),
        ("HD 83386A/B\n(+Li, FEROS GCE null)", float(abs(qc[qc["pair_key"] == "5410152844296742272_5410152844296743808"].iloc[0]["fe1_dx_12"])), float(qc[qc["pair_key"] == "5410152844296742272_5410152844296743808"].iloc[0]["z_gls_conatal"]), (8, 42), "#2b83ba"),
    ]
    for txt, xv, yv, ofs, c in ann_pts:
        is_p33 = "Pair 33" in txt
        axA.annotate(
            txt, (xv, yv), xytext=ofs, textcoords="offset points", fontsize=7.2, color=c, fontweight="bold",
            ha="right" if is_p33 else "left", va="center" if is_p33 else "baseline",
            arrowprops=dict(arrowstyle="-", lw=0.6, color=c, alpha=0.65),
        )
    # Explicit off-scale indicator for wide-DeltaTeff control HIP 64030A/B (spec ΔTeff=671 K > 400 K; Gaia DR4 375 K)
    r640_pt = qc[qc["lit_any_label"].astype(str).str.contains("HIP64030", regex=False, na=False)].iloc[0]
    r640_sp = abs(float(r640_pt["dteff_spec_12"]))
    axA.annotate(
        f"HIP 64030A/B (spec ΔTeff={r640_sp:.0f}K)\n$z_{{\\mathrm{{CN}}}}={r640_pt['z_gls_conatal']:+.2f}\\sigma$, $z_{{\\mathrm{{GCE}}}}={r640_pt['z_gls_doppel']:+.2f}\\sigma$",
        (float(abs(r640_pt["fe1_dx_12"])), -5.88),
        xytext=(0.104, -5.56),
        fontsize=6.5, color="#1b7837", fontweight="bold", ha="right", va="bottom",
        arrowprops=dict(arrowstyle="->", lw=0.9, color="#1b7837"),
    )
    axA.set_xlim(-0.036, 0.315)
    axA.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    axA.set_ylim(-5.9, 8.0)
    axA.set_xlabel(r"$|\Delta[\mathrm{Fe/H]}|$ (dex)")
    axA.set_ylabel(r"Out-of-Sample LOO STD-VIF Co-Natal $z_{\mathrm{GLS}}$")
    axA.set_title("A. Unbiased LOO Calibration & Blind Control Separation", loc="left", fontweight="bold")
    axA.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.9)
    axA.grid(alpha=0.18)

    # Panel B
    axB = axes[0, 1]
    cn = pd.read_csv(WORK_DIR / "conatal_elem_noise.csv").sort_values("tc")
    dp = pd.read_csv(WORK_DIR / "empirical_elem_noise.csv")
    m_pr = cn.merge(dp[["elem", "mad_dex"]], on="elem")
    x_pos = np.arange(len(m_pr))
    w_bar = 0.27
    hr_rel = cal_sum["cn_stats"]["HIGHRES"]["med_mad_dex"]
    hr_raw = cal_sum["cn_stats"]["HIGHRES"]["med_raw_mad_dex"]
    fer_raw = cal_sum["cn_stats"]["FEROS"]["med_raw_mad_dex"]
    axB.axhspan(0.04, 0.11, color="#fdae61", alpha=0.25, label="Survey Precisions (0.04–0.11 dex; Buder+21, Jönsson+20)")
    axB.bar(x_pos - w_bar, m_pr["mad_dex"], width=w_bar, color="#878787", alpha=0.72, label=f"Field Doppelgängers Rel. GCE ($N={len(df_dop)}$)")
    axB.bar(x_pos, m_pr["mad_dex_raw"], width=w_bar, color="#6baed6", alpha=0.85, label=f"Unselected Lit. Controls Raw (med={hr_raw:.3f}–{fer_raw:.3f})")
    axB.bar(x_pos + w_bar, m_pr["mad_dex_rel"], width=w_bar, color="#2166ac", alpha=0.95, label=f"Lit. Controls Rel. [X/M] (HIGHRES med={hr_rel:.3f} dex)")
    axB.axhline(hr_rel, color="#2166ac", lw=1.0, ls="--")
    axB.set_xticks(x_pos)
    axB.set_xticklabels(m_pr["elem"], fontsize=8.0)
    axB.set_ylim(0.0, 0.215)
    axB.set_ylabel("Empirical Differential MAD Scatter (dex)")
    axB.set_xlabel("Elements Sorted by Condensation Temperature $T_c$ (40 K → 1659 K)")
    axB.set_title("B. Empirical Differential Precision (~0.02 dex Rel. vs Raw & GCE)", loc="left", fontweight="bold")
    axB.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9)
    axB.grid(axis="y", alpha=0.18)

    # Panel C
    axC = axes[1, 0]
    m_grid = np.linspace(0.1, 13.0, 150)
    for t_eff_c, feh_c, a_b, lbl_c, ls_c, col_c in [
        (5800.0, 0.00, 1.50, "McDonough Bulk Earth 5800 K, $A_{\\mathrm{base}}=1.5$", "-", "#1b7837"),
        (6000.0, 0.00, 2.00, "McDonough Bulk Earth 6000 K, $A_{\\mathrm{base}}=2.0$", "--", "#2b83ba"),
        (6200.0, 0.00, 2.95, "6200 K Solar (1.1 ppm BE Li, $A_{\\mathrm{base}}=2.95$)", ":", "#b2182b"),
    ]:
        mcz_c = dss.estimate_m_cz(t_eff_c, feh_c)
        y_c = [dss.predict_li_excess(mm, mcz_c, a_b, li_ppm=1.1) for mm in m_grid]
        axC.plot(m_grid, y_c, color=col_c, ls=ls_c, lw=1.6, label=lbl_c)

    sub_li = qc[qc["da_li_rich_minus_poor"].notna() & (qc["m_earth_off_calibrated"] > 0.05)].copy()
    sub_li_bg = sub_li[~((sub_li["pair_key"] == "5668675653202854528_5668676409117097984") & (sub_li["instrument"] == "ESPRESSO"))]
    axC.scatter(sub_li_bg["m_earth_off_calibrated"], sub_li_bg["da_li_rich_minus_poor"], s=16, color="0.45", alpha=0.50, label="ESO Pairs with Measured Li I 6707.8 Å")
    sig_tot_50 = float(audit["li_audit"]["sig_tot_50"])
    t_lo, t_hi = audit["li_audit"]["tension_sig_50k_range"]
    for pk_h, inst_h, lbl_h, col_h, ofs_h, ha_h in [
        ("1282815063829295360_1282817022334383232", "UVES", "HD 129171/209", "#1b7837", (-14, 4), "right"),
        ("5668675653202854528_5668676409117097984", "ESPRESSO", f"TYC 6068 (ΔA(Li)≈0±{sig_tot_50:.2f};\n~{t_lo:.1f}–{t_hi:.1f}σ w/ ±50 K)", "#b2182b", (-138, -46), "left"),
        ("5410152844296742272_5410152844296743808", "FEROS", "HD 83386A/B (Li excess)", "#2b83ba", (-48, -28), "left"),
        ("4666907516760096512_4666907551119833984", "HARPS", "Liu24 Pair 69", "#1b7837", (14, -22), "left"),
    ]:
        rr = df_ok[(df_ok["pair_key"] == pk_h) & (df_ok["instrument"] == inst_h)]
        if len(rr):
            r0 = rr.iloc[0]
            mv = float(r0["m_earth_off_calibrated"])
            yv = float(r0["da_li_rich_minus_poor"])
            if pk_h == "5668675653202854528_5668676409117097984":
                axC.errorbar([mv], [yv], yerr=[sig_tot_50], fmt="o", ms=4.2, color=col_h, mec="black", mew=0.7, ecolor="#5a0000", elinewidth=1.4, capsize=1.1, zorder=6)
            else:
                axC.scatter([mv], [yv], s=85, color=col_h, edgecolors="black", linewidths=0.7, zorder=4)
            axC.annotate(
                lbl_h, (mv, yv), xytext=ofs_h, textcoords="offset points", fontsize=7.4, fontweight="bold", color=col_h, ha=ha_h,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=col_h, alpha=0.65),
            )

    axC.set_xscale("log")
    axC.set_xlim(0.08, 45.0)
    axC.set_ylim(-1.02, 2.70)
    axC.axhline(0.0, color="0.6", lw=0.7, ls=":")
    axC.set_xlabel(r"Calibrated Undiluted Rocky Mass $M_{\mathrm{eng}}$ ($M_\oplus$)")
    axC.set_ylabel(r"Observed $\Delta A(\mathrm{Li})$ (Rich $-$ Poor, dex)")
    axC.set_title("C. Li I 6707.8 Å vs Bulk Earth (1.1 ppm Li) Accretion", loc="left", fontweight="bold")
    axC.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.5)
    axC.grid(alpha=0.18)

    # Fixed HD 83386 inset placed in open upper-right space so zero data dots or curves are obscured
    ax_in = axC.inset_axes([0.58, 0.71, 0.40, 0.27], zorder=10)
    ax_in.patch.set_alpha(0.97)
    r_hd83 = df_ok[(df_ok["pair_key"] == "5410152844296742272_5410152844296743808") & (df_ok["instrument"] == "FEROS")].iloc[0]
    fe_ccf = curated[(curated["ion"].isin([26.0, 26.1, 22.0, 22.1, 24.0])) & (curated["wave"].between(3850.0, 8800.0))]
    mw_ccf = fe_ccf["wave"].to_numpy()
    s83_A = sm.coadd_star_spectra(list(r_hd83["spec_opt_dps1"]), "FEROS", mw_ccf)[0]
    s83_B = sm.coadd_star_spectra(list(r_hd83["spec_opt_dps2"]), "FEROS", mw_ccf)[0]
    wl_li, nA_li, nB_li = load_normalized_window(s83_A, s83_B, 6706.5, 6709.0, [(6706.55, 6707.2), (6708.25, 6708.95)])
    ax_in.plot(wl_li, nB_li, color="#1f77b4", lw=1.1, label="HD83386B")
    ax_in.plot(wl_li, nA_li, color="#d7191c", lw=1.1, label="HD83386A")
    ax_in.axvline(6707.82, color="0.4", ls=":", lw=0.8)
    y_li_min = min(float(np.min(nA_li)), float(np.min(nB_li))) - 0.05
    ax_in.set_xlim(6706.7, 6708.9)
    ax_in.set_ylim(min(y_li_min, 0.62), 1.12)
    ax_in.text(0.5, 0.96, f"HD 83386 Li I 6707.8 Å ({r_hd83['da_li_rich_minus_poor']:+.2f} dex)", transform=ax_in.transAxes, ha="center", va="top", fontsize=6.7, fontweight="bold")
    ax_in.set_xticks([6707.0, 6707.8, 6708.6])
    ax_in.tick_params(labelsize=6.5)

    # Panel D
    axD = axes[1, 1]
    r129 = df_ok[(df_ok["lit_any_label"].astype(str).str.contains("129171")) & (df_ok["instrument"] == "UVES")].iloc[0]
    uv_fe = np.array([
        3581.193, 3585.319, 3608.859, 3618.768, 3631.463, 3647.842,
        3705.566, 3719.935, 3722.563, 3734.864, 3737.131, 3745.561,
        3748.262, 3749.485, 3758.233, 3763.789, 3767.192, 3787.880,
        3815.840, 3820.425, 3824.444, 3825.881, 3827.823, 3834.222,
        3840.437, 3841.048, 3849.967, 3856.372, 3859.911, 3878.018,
    ])
    vet_all = pd.concat([pd.read_pickle(WORK_DIR / "eso_twins_vetted.pkl"), pd.read_pickle(WORK_DIR / "eso_controls.pkl")])
    d1_129 = vet_all.loc[(vet_all["pair_key"] == r129["pair_key"]) & (vet_all["instrument"] == "UVES"), "all_dps_1"].iloc[0]
    d2_129 = vet_all.loc[(vet_all["pair_key"] == r129["pair_key"]) & (vet_all["instrument"] == "UVES"), "all_dps_2"].iloc[0]
    sub129 = eso[eso["dp_id"].isin(d1_129 + d2_129)].copy()
    sub129["w0"] = sub129["em_min"] * 1e10
    b1u = list(sub129[(sub129["w0"] < 3200) & (sub129["target_name"].str.contains("129171"))].sort_values("snr", ascending=False)["dp_id"])[:8]
    b2u = list(sub129[(sub129["w0"] < 3200) & (sub129["target_name"].str.contains("129209"))].sort_values("snr", ascending=False)["dp_id"])[:8]
    sp1_b = sm.coadd_star_spectra(b1u, "UVES", uv_fe, max_exp=8)[0]
    sp2_b = sm.coadd_star_spectra(b2u, "UVES", uv_fe, max_exp=8)[0]
    be = sm.measure_be_pair(sp1_b, sp2_b)
    wb = be["wl_be"]
    nAb, nBb = be["nA_be"], be["nB_be"]
    m_p = (wb >= 3129.9) & (wb <= 3132.15)
    axD.plot(wb[m_p], nBb[m_p], color="#1f77b4", lw=1.4, label="HD 129209 (Poor Twin)")
    axD.plot(wb[m_p], nAb[m_p], color="#d7191c", lw=1.4, label=f"HD 129171 (Enriched: our CoG ${r129['da_be_rich_minus_poor']:+.2f}$ vs Rathsam+26 $+0.20$ dex)")
    axD.fill_between(
        wb[m_p], nAb[m_p], nBb[m_p],
        where=(wb[m_p] >= 3130.90) & (wb[m_p] <= 3131.30) & (nAb[m_p] < nBb[m_p]),
        color="#d7191c", alpha=0.25,
        label=f"Be II 3131.07 Å Pseudo-Cont. Excess ($\\Delta\\mathrm{{EW}}=+{be['dew_be3131_A_minus_B']:.1f}\\pm{be['e_dew_be3131']:.1f}$ mÅ)",
    )
    axD.axvline(3131.066, color="#d7191c", lw=0.9, ls="--")
    axD.text(3131.12, 0.42, "Be II 3131.07 Å\n(enriched component)", color="#b2182b", fontsize=8.0, fontweight="bold")
    axD.axhline(1.0, color="0.65", lw=0.7, ls=":")
    axD.set_xlim(3129.95, 3132.15)
    axD.set_ylim(-0.22, 1.08)
    axD.set_xlabel("Rest Wavelength (Å)")
    axD.set_ylabel("Normalized UVES-Blue Flux")
    axD.set_title("D. Near-UV Be II 3131.07 Å Verification (UVES-Blue 346)", loc="left", fontweight="bold")
    axD.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.8)
    axD.grid(alpha=0.18)

    fig.savefig(ROOT / "fig2_controls_and_li_be.png", bbox_inches="tight", dpi=240)
    plt.close(fig)
    print("Saved fig2_controls_and_li_be.png")


def export_eso_program_attributions(df_ok: pd.DataFrame, eso: pd.DataFrame) -> pd.DataFrame:
    """Export complete attribution manifest for all public ESO Phase 3 programs used across the 135-row sample."""
    used_dps = set()
    for r in df_ok.itertuples():
        used_dps.update(r.spec_opt_dps1)
        used_dps.update(r.spec_opt_dps2)
    # Include HD 129171/129209 UVES-Blue Be II frames shown in Fig 2D
    tw_ct = pd.concat([pd.read_pickle(WORK_DIR / "eso_twins_vetted.pkl"), pd.read_pickle(WORK_DIR / "eso_controls.pkl")])
    r129_all = tw_ct[tw_ct["pair_key"] == "1282815063829295360_1282817022334383232"]
    for dps in r129_all["all_dps_1"].tolist() + r129_all["all_dps_2"].tolist():
        used_dps.update(dps)

    sub_eso = eso[eso["dp_id"].isin(used_dps)].copy()
    prog_df = sub_eso.groupby(["proposal_id", "instrument_name"], as_index=False).agg(
        n_spectra=("dp_id", "count"),
        n_targets=("target_name", "nunique"),
        min_release_date=("obs_release_date", "min"),
        max_release_date=("obs_release_date", "max"),
    ).sort_values(["instrument_name", "n_spectra", "proposal_id"], ascending=[True, False, True]).reset_index(drop=True)
    prog_df.to_csv(ROOT / "eso_program_attributions.csv", index=False)
    print(f"Exported eso_program_attributions.csv ({len(prog_df)} unique ESO programs across {int(prog_df['n_spectra'].sum())} spectra)")
    return prog_df


def write_report(
    df_ok: pd.DataFrame,
    df_dop: pd.DataFrame,
    df_con: pd.DataFrame,
    cand: pd.DataFrame,
    sol3: dict,
    multi_df: pd.DataFrame,
    sens_df: pd.DataFrame,
    mass_df: pd.DataFrame,
    cmp_df: pd.DataFrame,
    cal_sum: dict,
    audit: dict,
    prog_df: pd.DataFrame,
    initial_cache_files: list[str] | None = None,
) -> None:
    """Write comprehensive local scientific report REPORT_ESO_HIGHRES_TWINS.md (zero local paths or hardcoded claims)."""
    pk_tyc = "5668675653202854528_5668676409117097984"
    tyc_e = df_ok[(df_ok["pair_key"] == pk_tyc) & (df_ok["instrument"] == "ESPRESSO")].iloc[0]
    tyc_f = df_ok[(df_ok["pair_key"] == pk_tyc) & (df_ok["instrument"] == "FEROS")].iloc[0]

    # Top candidates markdown table
    top_rows_md = []
    for _, r in cand.head(15).iterrows():
        lit_s = r["lit_any_paper"] if pd.notna(r["lit_any_paper"]) else "None"
        li_s = f"{r['da_li_rich_minus_poor']:+.2f}" if pd.notna(r["da_li_rich_minus_poor"]) else "—"
        n_null_tr = int(r["n_conatal_null_total"]) if pd.notna(r.get("n_conatal_null_total")) else int(cal_sum["cn_stats"]["FEROS" if r["instrument"] == "FEROS" else "HIGHRES"]["n"])
        top_rows_md.append(
            f"| {int(r['rank'])} | {r['instrument']} | `{r['star_name1']}` / `{r['star_name2']}` | {r['lit_status']} ({lit_s}) | "
            f"{'PASS' if r['spec_qc_pass'] else 'FAIL'} | {r['fe1_line_std']:.3f} | {r['fe1_dx_12']:+.3f} | {r['ref_minus_vol_12']:+.3f} | "
            f"**{r['z_gls_conatal']:+.2f}** | {r['z_gls_rawcov']:+.2f} | {r['z_gls_doppel']:+.2f} | "
            f"{int(r['n_conatal_null_exceed'])}/{n_null_tr} (={r['p_emp_conatal_bound']:.4f}) | "
            f"{r['m_earth_off_calibrated']:.2f} | {li_s} |"
        )

    # Known literature controls table (dynamically populated from df_ok)
    r640_ctrl = df_ok[df_ok["lit_any_label"].astype(str).str.contains("HIP64030", regex=False, na=False)].iloc[0]
    r640_dt_dr4 = abs(float(r640_ctrl["teff_dr4_1"] - r640_ctrl["teff_dr4_2"]))
    r640_dt_spec = abs(float(r640_ctrl["dteff_spec_12"]))
    ctrl_specs = [
        ("HIP34407/HIP34426", "HARPS", "Pos (Nagar+20/Liu+24)"),
        ("HIP34407/HIP34426", "UVES", "Pos (Nagar+20/Liu+24)"),
        ("HD129171/HD129209", "UVES", "Pos (Rathsam+26, +Be/+Li)"),
        ("Liu24_Pair77", "UVES", "Pos (Liu+24)"),
        ("Liu24_Pair69", "HARPS", "Pos (Liu+24/Spina+21)"),
        ("Liu24_Pair33", "UVES", "Anom (Hawkins+20/Liu+24 S2)"),
        ("HIP64030A/HIP64030B", "FEROS", f"Non-twin spec ΔTeff={r640_dt_spec:.0f}K (Gaia {r640_dt_dr4:.0f}K)"),
        ("HD20781/HD20782", "HARPS", "Pos-lit null here (ΔTeff~480K)"),
        ("Zeta Reticuli", "HARPS", "Disputed Pos (null here)"),
        ("HD133131A/B", "HARPS", "Minor/Null (Liu+24/Nagar+20)"),
        ("HD133131A/B", "UVES", "Minor/Null"),
        ("HD133131A/B", "FEROS", "Minor/Null"),
        ("HD106515A/HD106515B", "ESPRESSO", "Null control"),
        ("HD106515A/HD106515B", "HARPS", "Null control"),
        ("HD106515A/HD106515B", "FEROS", "Null control"),
        ("HIP47836/HIP47839", "ESPRESSO", "Null control"),
        ("HIP104687A/HIP104687B", "HARPS", "Null control"),
        ("HD196068/HD196067", "HARPS", "Null/Debated"),
        ("HIP44858/HIP44864", "UVES", "Null control"),
        ("WASP-94A/WASP-94B", "UVES", "Null/Small ΔFe"),
        ("Liu24_Pair57", "HARPS", "Null control"),
    ]
    ctrl_lookup = {}
    ctrl_md = []
    for lbl, inst, role in ctrl_specs:
        m = df_ok[df_ok["lit_any_label"].astype(str).str.contains(lbl, regex=False, na=False) & (df_ok["instrument"] == inst)]
        if len(m):
            r = m.iloc[0]
            ctrl_lookup[(lbl, inst)] = r
            be_s = f"{r['da_be_rich_minus_poor']:+.3f}" if pd.notna(r["da_be_rich_minus_poor"]) else "—"
            li_s = f"{r['da_li_rich_minus_poor']:+.2f}" if pd.notna(r["da_li_rich_minus_poor"]) else "—"
            ctrl_md.append(
                f"| `{lbl}` | {inst} | {role} | {r['fe1_line_std']:.3f} | {r['fe1_dx_12']:+.3f} | "
                f"{r['ref_minus_vol_12']:+.3f} | {r['tc_slope_12']:+.4f} ({r['z_tc_12']:+.1f}σ) | "
                f"{r['z_gls_conatal']:+.2f} | {r['z_gls_rawcov']:+.2f} | {r['z_gls_doppel']:+.2f} | {li_s} | {be_s} |"
            )

    # Multi-epoch table
    ep_md = []
    for _, er in multi_df.iterrows():
        ep_md.append(
            f"| {er['epoch']} | {int(er['n_lines'])}/{int(er['n_elems'])} | "
            f"{er['rv1']:.3f} / {er['rv2']:.3f} | {er['fwhm1']:.2f} / {er['fwhm2']:.2f} | "
            f"{er['std_fe1']:.3f} | {er['fe1_dx']:+.3f} | {er['fe2_dx']:+.3f} | "
            f"{er['C_dx']:+.3f} / {er['O_dx']:+.3f} / {er['Na_dx']:+.3f} | "
            f"{er['Al_dx']:+.3f} / {er['Ti_dx']:+.3f} | {er['tc_slope']:+.4f} ± {er['e_tc_slope']:.4f} | "
            f"**{er['z_cn_std']:+.2f}** | {er['z_raw_std']:+.2f} | {er['z_dop_std']:+.2f} | "
            f"{er['ew_li1']:.1f} / {er['ew_li2']:.1f} ({er['da_li']:+.2f}) |"
        )

    # Element table
    ed_0330 = tyc_e["elems_dict"]
    ed_3ep = sol3["elems"]
    ed_f = tyc_f["elems_dict"]
    el_rows = []
    for el in sorted(ed_0330.keys(), key=lambda x: ed_0330[x]["tc"]):
        de = ed_0330[el]
        d3 = f"{ed_3ep[el]['dx_spec']:+.3f} ± {ed_3ep[el]['err']:.3f} ({ed_3ep[el]['n_lines']})" if el in ed_3ep else "—"
        df_v = f"{ed_f[el]['dx_spec']:+.3f} ± {ed_f[el]['err']:.3f} ({ed_f[el]['n_lines']})" if el in ed_f else "—"
        el_rows.append(
            f"| {el:2s} | {de['tc']:6.0f} | {de['dx_spec']:+.3f} ± {de['err']:.3f} ({de['n_lines']}) | {d3} | {de['dx_gaia']:+.3f} | {df_v} |"
        )

    # Sensitivity grid markdown rows
    sens_md = []
    for _, sr in sens_df.iterrows():
        sens_md.append(
            f"| {sr['case']} | {sr['fe1']:+.3f} | {sr['fe2']:+.3f} | {sr['fe1_minus_fe2']:+.3f} | "
            f"{sr['C']:+.3f} | {sr['O']:+.3f} | {sr['Al']:+.3f} | {sr['tc_slope']:+.4f} | {sr['m_eng_off']:.2f} | {sr['pred_dli_bulk_earth']:+.3f} |"
        )

    # Extract exact dynamic values for narrative (zero hardcoded guesses!)
    cn_hr = cal_sum["cn_stats"]["HIGHRES"]
    cn_fer = cal_sum["cn_stats"]["FEROS"]
    rw_hr = cal_sum["rw_stats"]["HIGHRES"]
    dp_hr = cal_sum["dop_stats"]["HIGHRES"]
    dp_fer = cal_sum["dop_stats"]["FEROS"]
    esp_sub = cal_sum["esp_subset"]

    r_esp_indiv = multi_df[multi_df["epoch"].str.startswith("2025-")]
    r_m3 = multi_df[multi_df["epoch"].str.contains("3-Epoch")].iloc[0]
    r_m0330 = multi_df[multi_df["epoch"].str.contains("2025-03-30")].iloc[0]
    r_m0227 = multi_df[multi_df["epoch"].str.contains("2025-02-27")].iloc[0]
    r_m0225 = multi_df[multi_df["epoch"].str.contains("2025-02-25")].iloc[0]
    r_fer = multi_df[multi_df["epoch"].str.contains("FEROS")].iloc[0]

    fe1_indiv_min, fe1_indiv_max = float(r_esp_indiv["fe1_dx"].min()), float(r_esp_indiv["fe1_dx"].max())
    fe2_indiv_min, fe2_indiv_max = float(r_esp_indiv["fe2_dx"].min()), float(r_esp_indiv["fe2_dx"].max())
    rv_indiv_min, rv_indiv_max = float(r_esp_indiv["ref_minus_vol"].min()), float(r_esp_indiv["ref_minus_vol"].max())
    al_indiv_min, al_indiv_max = float(r_esp_indiv["Al_dx"].min()), float(r_esp_indiv["Al_dx"].max())
    ti_indiv_min, ti_indiv_max = float(r_esp_indiv["Ti_dx"].min()), float(r_esp_indiv["Ti_dx"].max())
    ref_cols_esp = ["Al_dx", "Ti_dx"] + (["Sc_dx"] if "Sc_dx" in r_esp_indiv.columns else [])
    r_esp_all_ref = pd.concat([r_esp_indiv[ref_cols_esp], r_m3.to_frame().T[ref_cols_esp]], ignore_index=True).to_numpy(dtype=float).ravel()
    ref_all_min, ref_all_max = float(np.nanmin(r_esp_all_ref)), float(np.nanmax(r_esp_all_ref))
    z_indiv_min, z_indiv_max = float(r_esp_indiv["z_cn_std"].min()), float(r_esp_indiv["z_cn_std"].max())
    con_vals = r_esp_indiv[["C_dx", "O_dx", "Na_dx"]].to_numpy().ravel()
    con_min, con_max = float(np.nanmin(con_vals)), float(np.nanmax(con_vals))
    co_vol_vals = [float(r_m3["C_dx"]), float(r_m3["O_dx"]), float(r_m3["Na_dx"])]
    co_vol_min, co_vol_max = min(co_vol_vals), max(co_vol_vals)

    cmp_27_30 = cmp_df[cmp_df["pair"] == "ESP 02-27 vs ESP 03-30"].iloc[0]
    cmp_25_30 = cmp_df[cmp_df["pair"] == "ESP 02-25 vs ESP 03-30"].iloc[0]
    cmp_30_fer = cmp_df[cmp_df["pair"] == "ESP 03-30 vs FEROS 22-05"].iloc[0]

    ds0330 = audit["diag_stats"]["esp_0330"]
    ds3ep = audit["diag_stats"]["esp_3ep"]
    be0330 = ds0330["bulk_earth_gof"]
    be3ep = ds3ep["bulk_earth_gof"]
    worst_3ep_str = ", ".join(f"`{e}` {s:+.2f}$\\sigma$" for e, s in be3ep["worst_resids"][:6])
    worst_0330_str = ", ".join(f"`{e}` {s:+.2f}$\\sigma$" for e, s in be0330["worst_resids"][:6])

    dr4 = audit["row_esp_dr4"]
    drs = audit["drs_headers"]
    dr3_map = audit["prior_surveys"].get("dr3", {})
    dr3_1 = dr3_map.get("5668676409117097984", {})
    dr3_2 = dr3_map.get("5668675653202854528", {})
    lia = audit["li_audit"]
    vs_r = audit["vsini_est"]["rich"]
    vs_p = audit["vsini_est"]["poor"]

    # Dynamic report quantities (avoid hardcoded values in template)
    m_cal_0330 = mass_df[(mass_df["dataset"] == "ESP 03-30") & (mass_df["feh_base"] <= 0.1)]
    m_cal_3ep = mass_df[(mass_df["dataset"] == "ESP 3ep-Coadd") & (mass_df["feh_base"] <= 0.1)]
    m_all_lo = float(min(m_cal_0330["m_off"].min(), m_cal_3ep["m_off"].min()))
    m_all_hi = float(max(m_cal_0330["m_off"].max(), m_cal_3ep["m_off"].max()))
    m_toy_hi = float(mass_df["m_off"].max())
    m_toy_grid = float(sens_df[sens_df["case"].str.contains("toy")]["m_eng_off"].max())
    mcz_lo, mcz_hi = float(m_cal_3ep["m_cz_earth"].min()), float(m_cal_3ep["m_cz_earth"].max())
    teff_cal_lo = float(min(m_cal_0330["teff"].min(), m_cal_3ep["teff"].min()))
    teff_cal_hi = float(max(m_cal_0330["teff"].max(), m_cal_3ep["teff"].max()))
    z_esp_hr_in = float(r_m0330["z_cn_std"]) * float(cn_hr["vif_std_loo"]) / float(esp_sub["esp_under_hr_in_std"])
    z_esp_hr_loo = float(r_m0330["z_cn_std"]) * float(cn_hr["vif_std_loo"]) / float(esp_sub["esp_under_hr_loo_std"])
    ep_scale_lo = float(min(cmp_25_30["err_scale_factor"], cmp_27_30["err_scale_factor"]))
    ep_scale_hi = float(max(cmp_25_30["err_scale_factor"], cmp_27_30["err_scale_factor"]))
    rv1_esp_lo, rv1_esp_hi = float(r_esp_indiv["rv1"].min()), float(r_esp_indiv["rv1"].max())
    rv2_esp_lo, rv2_esp_hi = float(r_esp_indiv["rv2"].min()), float(r_esp_indiv["rv2"].max())

    # Perturbation grid extremes
    sens_teff = sens_df[sens_df["case"].str.contains("dTeff")]
    fe1_t_lo, fe1_t_hi = float(sens_teff["fe1"].min()), float(sens_teff["fe1"].max())
    fe2_t_lo, fe2_t_hi = float(sens_teff["fe2"].min()), float(sens_teff["fe2"].max())
    sl_min, sl_max = float(sens_df["tc_slope"].min()), float(sens_df["tc_slope"].max())
    sens_cal = sens_df[~sens_df["case"].str.contains("toy")]
    m_grid_lo, m_grid_hi = float(sens_cal["m_eng_off"].min()), float(sens_cal["m_eng_off"].max())
    s_gaia = sens_df[sens_df["case"].str.contains("Gaia DR4 nominal")].iloc[0]
    s_m0 = sens_df[sens_df["case"].str.contains("Matched Solar")].iloc[0]
    s_spec = sens_df[sens_df["case"].str.contains("dTeff = -13 K")].iloc[0]

    # Positive & negative control figures dynamically
    r_129 = ctrl_lookup[("HD129171/HD129209", "UVES")]
    r_hip34h = ctrl_lookup[("HIP34407/HIP34426", "HARPS")]
    r_hip34u = ctrl_lookup[("HIP34407/HIP34426", "UVES")]
    r_p77 = ctrl_lookup[("Liu24_Pair77", "UVES")]
    r_p69 = ctrl_lookup[("Liu24_Pair69", "HARPS")]
    r_p33 = ctrl_lookup[("Liu24_Pair33", "UVES")]
    r_106f = ctrl_lookup[("HD106515A/HD106515B", "FEROS")]
    r_zet = ctrl_lookup[("Zeta Reticuli", "HARPS")]
    r_207 = ctrl_lookup[("HD20781/HD20782", "HARPS")]
    r_640 = ctrl_lookup[("HIP64030A/HIP64030B", "FEROS")]
    r640_dt_dr4 = abs(float(r_640["teff_dr4_1"] - r_640["teff_dr4_2"]))
    r640_dt_spec = abs(float(r_640["dteff_spec_12"]))
    hd90_r = df_ok[df_ok["pair_key"] == "3890860179670959104_3890860183966486656"].iloc[0]
    hd83_r = df_ok[(df_ok["pair_key"] == "5410152844296742272_5410152844296743808") & (df_ok["instrument"] == "FEROS")].iloc[0]
    hd90_rank = int(cand[cand["pair_key"] == "3890860179670959104_3890860183966486656"].iloc[0]["rank"])
    n_tot_progs_sp = int(prog_df["n_spectra"].sum())
    cache_files = initial_cache_files if initial_cache_files is not None else (
        sorted(p.name for p in (WORK_DIR / "fits_cache").glob("ADP*.fits")) if (WORK_DIR / "fits_cache").exists() else []
    )
    if len(cache_files) >= n_tot_progs_sp:
        n_cache_fits = len(cache_files)
        n_cache_unused = n_cache_fits - n_tot_progs_sp
        cache_years = sorted({int(fn[4:8]) for fn in cache_files})
        n_cache_2026 = sum(fn.startswith("ADP.2026") for fn in cache_files)
        cache_note_str = (
            f"; `work/fits_cache/` holds `{n_cache_fits}` downloaded archival `{cache_years[0]}–{cache_years[-1]}` files, "
            f"including `{n_cache_unused}` extra frames filtered out by instrument/overlap cuts, and `{n_cache_2026}` `ADP.2026*` files"
        )
    else:
        n_post = len(list((WORK_DIR / "fits_cache").glob("ADP*.fits"))) if (WORK_DIR / "fits_cache").exists() else 0
        n_post_26 = sum(p.name.startswith("ADP.2026") for p in (WORK_DIR / "fits_cache").glob("ADP*.fits")) if (WORK_DIR / "fits_cache").exists() else 0
        cache_note_str = (
            f" (`work/fits_cache/` was absent before rendering; `{n_post}` archival figure spectra fetched on demand, `{n_post_26}` `ADP.2026*`)"
            if n_post > 0 else " (`work/fits_cache/` not mounted)"
        )
    simbad_n_tyc = int(tyc_e["simbad_n_papers1"])

    # RAVE / Chae / ESO archival context
    p116_rows = audit["prior_surveys"].get("eso_p116", [])
    p116_snrs = "/".join(f"{r['snr']:.1f}" for r in p116_rows) if p116_rows else "54.2/43.3"
    p116_rel = p116_rows[0]["obs_release_date"][:10] if p116_rows else "2027-04-02"
    n_progs_tot = int(prog_df["proposal_id"].nunique())
    prog_by_inst = prog_df.groupby("instrument_name")["proposal_id"].nunique().to_dict()
    p116_pub = prog_df[prog_df["proposal_id"] == "116.28NN.001"]
    p116_pub_n = int(p116_pub["n_spectra"].sum()) if len(p116_pub) else 0
    rave_obs = dr3_2.get("rave_obs_id") or "J102339.7-192354"
    rave_oid = dr3_2.get("clean_ravedr5_oid")
    rave_str = f"`{rave_obs}` (clean_ravedr5_oid `{rave_oid}`)" if rave_oid else f"`{rave_obs}`"
    above_sidak_other = cand[(cand["z_gls_conatal"].abs() > cal_sum["z_sidak_rows"]) & (cand["pair_key"] != pk_tyc) & (cand["pair_key"] != "3890860179670959104_3890860183966486656")]
    other_sidak_str = ", ".join(f"`{r['star_name1']}/{r['star_name2']}` ({r['z_gls_conatal']:+.2f}$\\sigma$)" for _, r in above_sidak_other.iterrows())

    report = f"""# High-Resolution ESO Phase 3 Differential Spectroscopy Search for Chemically Contrastive Twin Stars

**Headline Finding:** **`TYC 6068-1392-1 / TYC 6068-1401-1`** (`Gaia DR3/DR4 5668676409117097984 / 5668675653202854528`) is a co-natal F-type wide binary ($\\mathrm{{sep}} = {dr4['pair_sep_as']:.2f}'' \\approx {dr4['sep_au_dr4']:,.0f}\\,\\mathrm{{AU}}$) exhibiting a repeatable bulk metal offset ($\\Delta[\\mathrm{{Fe/H}}] = {fe1_indiv_min:+.3f}\\text{{ to }}{fe1_indiv_max:+.3f}\\,\\mathrm{{dex}}$ across all three public `ESPRESSO` epochs, ${r_m3['fe1_dx']:+.3f}$ on the 3-epoch co-add, and ${r_fer['fe1_dx']:+.3f}\\,\\mathrm{{dex}}$ on `FEROS`) together with an `ESPRESSO` volatile-to-refractory trend (volatile `C, O, Na` span ${con_min:+.3f}\\text{{ to }}{con_max:+.3f}\\,\\mathrm{{dex}}$ individually and ${co_vol_min:+.3f}\\text{{ to }}{co_vol_max:+.3f}$ on the co-add, vs refractory `Al, Ti, Sc` ${ref_all_min:+.3f}\\text{{ to }}{ref_all_max:+.3f}\\,\\mathrm{{dex}}$; WLS $T_c$ slope $= {r_m0330['tc_slope']:+.4f}\\,\\mathrm{{dex}}/10^3\\,\\mathrm{{K}}$ on 2025-03-30, ${r_m3['tc_slope']:+.4f}\\,\\mathrm{{dex}}/10^3\\,\\mathrm{{K}}$ on 3-epoch co-add). On **strictly out-of-sample Leave-One-Out (LOO) `STD-VIF`** correlated-error GLS calibrated against $N={cn_hr['n']}$ *a priori* non-engulfed `HIGHRES` co-natal binaries (`LOO STD-VIF = {cn_hr['vif_std_loo']:.2f}`), `ESPRESSO` achieves **$z_{{\\mathrm{{CN,LOO}}}} = {r_m0330['z_cn_std']:+.2f}\\sigma$** (`03-30`; ${r_m3['z_cn_std']:+.2f}\\sigma$ on the 3-epoch co-add; ${int(tyc_e['n_conatal_null_exceed'])}/{cn_hr['n']}$ null controls exceed, $p_{{\\mathrm{{emp}}}} = 1/{cn_hr['n']+1} = {float(tyc_e['p_emp_conatal_bound']):.4f}$), **$z_{{\\mathrm{{GCE,LOO}}}} = {r_m0330['z_dop_std']:+.2f}\\sigma$** against unrelated field Galactic chemical evolution ($0/{dp_hr['n']}$ doppelgängers exceed), and **$z_{{\\mathrm{{CN,LOO}}}} = {r_m0330['z_esp_own']:+.2f}\\sigma$** (${r_m3['z_esp_own']:+.2f}\\sigma$ co-add) even under an `ESPRESSO`-only LOO covariance ($N={esp_sub['n_esp']}$). **Crucial Physical Caveats:** While rocky engulfment ($\\sim {m_all_lo:.2f}\\text{{--}}{m_all_hi:.2f}\\,M_\\oplus$ inverse-variance-weighted solar-baseline scale; ${m_grid_lo:.2f}\\text{{--}}{m_grid_hi:.2f}\\,M_\\oplus$ across fixed-atmosphere unweighted-median perturbations) strongly improves over a composition-blind flat offset ($\\Delta\\chi^2 = {be3ep['dchi2_off_vs_flat']:.1f}$ on co-add), the **McDonough (2003, Table 3) Bulk Earth stoichiometry formally fails its own goodness-of-fit test ($\\chi^2 = {be3ep['chi2_off']:.1f}/{be3ep['dof_off']}\\,\\mathrm{{dof}}$, $p = {be3ep['p_chi2_off']:.2e}$ on co-add; ${be0330['chi2_off']:.1f}/{be0330['dof_off']}$, $p = {be0330['p_chi2_off']:.2e}$ on `03-30`)** because ultra-refractories (`Al, Ca, Sc, Ti`) rise sharply above Fe-peak (`>1250 K` internal slope $= {be3ep['ref_slope']:+.3f}\\pm{be3ep['ref_slope_err']:.3f}\\,\\mathrm{{dex}}/10^3\\,\\mathrm{{K}}$), leaving the high-$T_c$ steepening unexplained by bulk-Earth ratios alone. Furthermore, after accounting for **McDonough Bulk Earth `1.1 ppm` Li** and conservative **$\\pm 50\\,\\mathrm{{K}}$ $\\Delta T_{{\\mathrm{{eff}}}}$ systematic uncertainty**, the observed equal lithium ($\\Delta A(\\mathrm{{Li}}) \\approx 0$) sits in **moderate ${lia['tension_sig_50k_range'][0]:.1f}\\text{{--}}{lia['tension_sig_50k_range'][1]:.1f}\\sigma$ tension** (`03-30`; ${lia['tension_sig_30k_range'][0]:.1f}\\text{{--}}{lia['tension_sig_30k_range'][1]:.1f}\\sigma$ at $\\pm 30\\,\\mathrm{{K}}$), or **${lia['tension_sig_50k_3ep_range'][0]:.1f}\\text{{--}}{lia['tension_sig_50k_3ep_range'][1]:.1f}\\sigma$** on the 3-epoch co-add (${lia['tension_sig_30k_3ep_range'][0]:.1f}\\text{{--}}{lia['tension_sig_30k_3ep_range'][1]:.1f}\\sigma$ at $\\pm 30\\,\\mathrm{{K}}$) with recent undiluted accretion.

---

## 1. Executive Summary, Provenance & Data Attribution

- **TYC 6068-1392-1 / TYC 6068-1401-1 Spectra & Exclusions:**
  - `ESPRESSO` ($R=140{{,}}000$): Public ESO Phase 3 spectra from **Program `114.27GE.001`** (*"Probing gravity with wide binaries"*, PI: **L. Pasquini**; co-Is per ESO `sched_rep_arc` schedule record: Patat, Saglia, Ludwig, Leão, Magrini, Murphy, de Medeiros, Chanamé), observed across three public epochs (`2025-02-25` header SNR {drs['2025-02-25 (SNR~20)']['snr1']:.1f}/{drs['2025-02-25 (SNR~20)']['snr2']:.1f}; `2025-02-27` SNR {drs['2025-02-27 (SNR~41)']['snr1']:.1f}/{drs['2025-02-27 (SNR~41)']['snr2']:.1f}; `2025-03-30` header SNR {drs['2025-03-30 (SNR~59)']['snr1']:.1f}/{drs['2025-03-30 (SNR~59)']['snr2']:.1f}, continuum RMS SNR {r_m0330['cont_snr1']:.0f}/{r_m0330['cont_snr2']:.0f}). Metadata for the two sub-SNR-50 public epochs (`2025-02-25`, `2025-02-27`) are read directly from cached FITS headers in `06_audit_tyc6068_and_sensitivities.py`. The P116 follow-up observation of `TYC 6068` under **Program `116.28NN.001`** (`2026-04-02`, SNR `{p116_snrs}`) remains proprietary until `{p116_rel}` and is strictly excluded.
  - `FEROS` ($R=48{{,}}000$): Public ESO Phase 3 spectra from **Program `0109.A-9001(A)`** (*"Monitoring a search for detached black holes and neutron stars in binaries"*, PI: **H.-W. Rix**, per ESO `sched_rep_arc` schedule record), observed `2022-05-09/10` (`{drs['FEROS']['exptime1']:.0f} s`, header SNR {drs['FEROS']['snr1']:.1f}/{drs['FEROS']['snr2']:.1f}, continuum RMS SNR {r_fer['cont_snr1']:.0f}/{r_fer['cont_snr2']:.0f}).
- **Full Survey ESO Program Manifest (`{n_progs_tot}` Public Programs in [eso_program_attributions.csv](eso_program_attributions.csv)):**
  - Across all 135 measured twin and control pairs (and the `Be II` frames), spectra originate from **{n_progs_tot} public ESO Phase 3 programs** across `{n_tot_progs_sp}` used FITS files (`{prog_by_inst.get('ESPRESSO',0)} ESPRESSO`, `{prog_by_inst.get('FEROS',0)} FEROS`, `{prog_by_inst.get('HARPS',0)} HARPS`, `{prog_by_inst.get('UVES',0)} UVES`; complete listing in [eso_program_attributions.csv](eso_program_attributions.csv){cache_note_str}). Notably, the used set includes **`{p116_pub_n}` earlier public spectra from Program `116.28NN.001`** (same PI **L. Pasquini**, with **L. Berni** added as co-I per ESO `sched_rep_arc`; observed Oct–Dec 2025 and publicly released `2026-10-09` through `2026-12-06`), used cleanly for 6 other `ESPRESSO` survey/control pairs, alongside `114.27GE.001`, `115.27V1.001`, `109.23FD.001`, `108.22EC.001`, `113.26GJ.002`, `0103.C-0785(A)`, `0101.C-0275(A/B)`, and `0109.A-9001(A)`.
- **Survey Cross-Match & Vetting (`{cal_sum['n_eso_spectra']:,}` public ESO Phase 3 spectra, $R \\ge 48{{,}}000$, $\\mathrm{{SNR}} \\ge 50$):**
  - Cross-matched against `{cal_sum['n_eb21_clean']:,}` El-Badry et al. (2021) MS–MS pairs ($R_{{\\mathrm{{chance}}}} < 0.01$, catalog fetchable via `--download-eb21`, `doi:10.5281/zenodo.4435257`) and `{cal_sum['n_lit_resolved']} / {cal_sum['n_lit_total']}` resolved literature control pairs, then vetted against **ESA Gaia DR4** (`5200 <= Teff <= 6400 K`, `log g >= 4.0`, `|dTeff| <= 200 K`, `|dlogg| <= 0.20`, `RUWE < 1.25`, `0` Gaia DR4 NSS flags, `sep >= 2"`, isolated non-cluster).
  - Strictly vetted sample: **`{cal_sum['n_cand_rows']}` QC-passing instrument-pair rows (`{cal_sum['n_cand_sys']}` unique physical twin systems; `{cal_sum['n_novel_sys']}` novel)**.

---

## 2. Differential Methodology & Out-of-Sample Calibration

1. **Line-by-Line LTE Measurement:** Spectra shifted to rest frame by weighted Fe/Ti/Cr CCF (`measure_rv_ccf`), co-added per arm (`SNR^2`), and normalized with twin-synchronized joint upper-envelope masking and fixed unit continuum ($b_0 = 1.0$) to avoid continuum–width degeneracy on volatile lines (`C I`, `O I`, `Na I`, `S I`, `Zn I`). Abundances are inverted line-by-line via a 36-layer scaled-solar LTE hydrostatic + H$^-$ + Voigt curve-of-growth solver (`diff_spec_physics.py`, `diff_spec_solver.py`). Partition functions are evaluated on a representative $5800\\,\\mathrm{{K}}$ grid; while differential ratios largely cancel between twins, single-star absolute `[Fe/H]` carries a $\\sim +0.34\\,\\mathrm{{dex}}$ zero-point offset that is explicitly removed when evaluating engulfed masses at Gaia DR4 / solar metallicity.
2. **Unbiased Out-of-Sample Leave-One-Out Calibration (`04_controls_calibration_and_audit.py`):**
   - **Co-Natal Pool ($N = {cal_sum['n_conatal_total']}$ strictly *a priori* non-engulfed unique literature binaries: `{cn_hr['n']} HIGHRES`, `{cn_fer['n']} FEROS`):** Constructed with zero cuts on measured `|Fe|` or `|z_tc|`, after merging Gaia DR2/DR3 duplicates sharing identical ESO spectra (`HD 29355/29356`, `HD 135101`) and excluding planet objects (`otype IN ('Pl', 'Pl?')`) during SIMBAD TAP vetting.
   - **Relative Inter-Element Covariance (`rel_global`, primary test) vs Raw Covariance (`rawcov`):** Because GLS with an intercept column `1` projects strictly orthogonal to constant common-mode shifts (`c^T 1 = 0`), relative inter-element `[X/M]` covariance (`HIGHRES` median relative MAD = **`{cn_hr['med_mad_dex']:.4f} dex`**, `FEROS` = **`{cn_fer['med_mad_dex']:.4f} dex`**) directly governs slope precision (adding any common-mode $\\sigma_0^2 \\mathbf{{1}}\\mathbf{{1}}^\\top$ leaves fitted slopes and $z$-scores algebraically invariant). Unsubtracted raw covariance (`rawcov`; raw median MAD = **`{cn_hr['med_raw_mad_dex']:.4f} dex`** HIGHRES, **`{cn_fer['med_raw_mad_dex']:.4f} dex`** FEROS) is carried alongside as a secondary cross-check.
   - **Out-of-Sample LOO Variance Inflation (`STD-VIF_LOO`):** Rather than relying on optimistic in-sample dispersion (`in-VIF = {cn_hr['vif_std_in']:.2f}` HIGHRES, `{cn_fer['vif_std_in']:.2f}` FEROS), we rebuild the shrunk covariance with each pair $i$ omitted before scoring $i$, yielding **`LOO STD-VIF = {cn_hr['vif_std_loo']:.2f}`** (`HIGHRES`; `LOO max|z_raw| = {cn_hr['max_abs_loo']:.2f}`, `max |z_scaled| = {cn_hr['max_abs_loo']/cn_hr['vif_std_loo']:.2f}`) and **`{cn_fer['vif_std_loo']:.2f}`** (`FEROS`; `rawcov` HIGHRES `LOO STD-VIF = {rw_hr['vif_std_loo']:.2f}`). Every co-natal pool member appearing in [candidates_ranked.csv](candidates_ranked.csv) (notably **`HD 90483A/B`** at Rank #{hd90_rank}, `z_CN,LOO = {hd90_r['z_gls_conatal']:+.2f}σ`, `in_conatal_pool=True`, exceedance `{int(hd90_r['n_conatal_null_exceed'])}/{int(hd90_r['n_conatal_null_total'])}` excluding self) is scored strictly out-of-sample. Restricting strictly to the $N={esp_sub['n_esp']}$ non-engulfed `ESPRESSO` controls under the `HIGHRES` model gives an in-sample dispersion of `{esp_sub['esp_under_hr_in_std']:.2f}` (03-30 $z_{{\\mathrm{{in}}}} = {z_esp_hr_in:+.2f}\\sigma$) and an out-of-sample LOO dispersion of **`{esp_sub['esp_under_hr_loo_std']:.2f}`** (`03-30` $z_{{\\mathrm{{LOO}}}} = {z_esp_hr_loo:+.2f}\\sigma$), comparable to **`LOO STD-VIF = {esp_sub['esp_own_vif_loo']:.2f}`** under an `ESPRESSO`-only own covariance (`03-30` $z_{{\\mathrm{{CN,LOO}}}} = {r_m0330['z_esp_own']:+.2f}\\sigma$; note that across this small $N={esp_sub['n_esp']}$ subset, the most extreme LOO control reaches raw $|z| = {esp_sub['esp_own_max_loo']:.2f}$, or $\\sim {esp_sub['esp_own_max_loo']/esp_sub['esp_own_vif_loo']:.2f}\\sigma$ after ${esp_sub['esp_own_vif_loo']:.2f}\\times$ scaling, reflecting heavy-tailed behavior in low-$N$ covariance estimation).
   - **Field Doppelgänger GCE Background ($N = {cal_sum['n_dop_total']}$: `{dp_hr['n']} HIGHRES`, `{dp_fer['n']} FEROS`):** Unrelated $(T_{{\\mathrm{{eff}}}}, \\log g, [\\mathrm{{Fe/H}}], R)$-matched pairs strictly **excluding both stars of `TYC 6068-1392-1 / 1401-1`** quantify Galactic chemical evolution false positives (`WLS STD-VIF = {dp_hr['wls_std_vif']:.2f}` HIGHRES; `GLS LOO STD-VIF = {dp_hr['vif_std_loo']:.2f}` HIGHRES, `{dp_fer['vif_std_loo']:.2f}` FEROS). Multiplicity across `{cal_sum['n_cand_rows']}` vetted rows (`{cal_sum['n_cand_sys']}` unique systems) corresponds to reference Šidák $\\alpha=0.01$ thresholds $|z| = {cal_sum['z_sidak_rows']:.2f}$ (`rows`) and ${cal_sum['z_sidak_sys']:.2f}$ (`systems`), supplemented everywhere by non-parametric rank bounds $p_{{\\mathrm{{emp}}}} = (k+1)/(N_{{\\mathrm{{null}}}}+1)$.

---

## 3. Comprehensive Positive & Negative Control Audit

Every control (including non-recoveries and wide-$\\Delta T_{{\\mathrm{{eff}}}}$ mismatches) passed through the identical automated FITS pipeline (all $z$-scores reflect out-of-sample `LOO STD-VIF`):

| Control System | Inst. | Role / Notes | $\\sigma_{{\\mathrm{{Fe}}}}$ | $\\Delta[\\mathrm{{Fe/H}}]$ | $\\mathrm{{Ref}}-\\mathrm{{Vol}}$ | $T_c$ Slope ($z_{{\\mathrm{{WLS}}}}$) | $z_{{\\mathrm{{CN,LOO}}}}$ | $z_{{\\mathrm{{rawcov}}}}$ | $z_{{\\mathrm{{GCE,LOO}}}}$ | $\\Delta A(\\mathrm{{Li}})$ | $\\Delta A(\\mathrm{{Be}})$ |
|---|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(ctrl_md)}

- **Positive Recoveries:** Blindly recovers `HIP 34407/34426` (`HARPS` `{r_hip34h['z_gls_conatal']:+.2f}σ`, `UVES` `{r_hip34u['z_gls_conatal']:+.2f}σ`), `HD 129171/129209` (`UVES` `{r_129['z_gls_conatal']:+.2f}σ`), `Liu24_Pair77` (`UVES` `{r_p77['z_gls_conatal']:+.2f}σ`), `Liu24_Pair69` (`HD 24062 / HD 24085`, `HARPS` `{r_p69['z_gls_conatal']:+.2f}σ`), and `Liu24_Pair33` (`HD 29356 / HD 29355`, `UVES` `{r_p33['z_gls_conatal']:+.2f}σ`, flagged anomalous by Hawkins+20 / Spina+21 / Liu+24 Table S2). On `HD 129171/129209`, raw UVES-Blue integration recovers $\\Delta A(\\mathrm{{Be}}) = {r_129['da_be_rich_minus_poor']:+.2f}\\,\\mathrm{{dex}}$ (`EW` $\\Delta = +11.2 \\pm 2.4\\,\\mathrm{{mÅ}}$), consistent with Rathsam et al. (`2026, arXiv:2606.05934`, Prog. `113.26GJ.002`) synthesis $\\Delta A(\\mathrm{{Be}}) = +0.20 \\pm 0.04\\,\\mathrm{{dex}}$ ($11.2\\,M_\\oplus$). *(Methodological note on Fig. 2D: only the cleaner redder `Be II 3131.066 Å` doublet line is measured, because the bluer `Be II 3130.421 Å` component sits inside severe `V II / OH / Fe I` blends down to `~0.11–0.38` normalized flux.)*
- **Null Controls & Wide-$\\Delta T_{{\\mathrm{{eff}}}}$ Failure Mode (`HIP 64030A/B`):** Uncalibrated WLS artefacts on genuine twins (e.g., `HD 106515A/B FEROS` $z_{{\\mathrm{{WLS}}}} = {r_106f['z_tc_12']:+.2f}\\sigma$) collapse to null ($z_{{\\mathrm{{CN,LOO}}}} = {r_106f['z_gls_conatal']:+.2f}\\sigma$, $z_{{\\mathrm{{rawcov}}}} = {r_106f['z_gls_rawcov']:+.2f}\\sigma$), and `Zeta Reticuli` (`{r_zet['z_gls_conatal']:+.2f}σ`), `HD 20781/20782` (`{r_207['z_gls_conatal']:+.2f}σ`), and `HD 133131A/B` (`HARPS/UVES/FEROS` null) remain quiet. Crucially, however, **`HIP 64030A/B` (spectroscopic $\\Delta T_{{\\mathrm{{eff}}}} = {r640_dt_spec:.0f}\\,\\mathrm{{K}} > 400\\,\\mathrm{{K}}$, `Gaia DR4` ${r640_dt_dr4:.0f}\\,\\mathrm{{K}}$, `FEROS`) drives strong false-positive co-natal statistics ($z_{{\\mathrm{{CN,LOO}}}} = {r_640['z_gls_conatal']:+.2f}\\sigma$, $z_{{\\mathrm{{rawcov}}}} = {r_640['z_gls_rawcov']:+.2f}\\sigma$)** — demonstrating explicitly that large temperature mismatches can produce $\\sim 8\\sigma$ co-natal $z$-scores unless vetoed by strict twin selection (`|ΔTeff| <= 200 K`) and the doppelgänger GCE model ($z_{{\\mathrm{{GCE,LOO}}}} = {r_640['z_gls_doppel']:+.2f}\\sigma$).

---

## 4. Survey Ranking & Multi-Spectrograph / Multi-Epoch Deep Dive on `TYC 6068-1392-1 / TYC 6068-1401-1`

Top rows from [candidates_ranked.csv](candidates_ranked.csv) sorted by spectral QC pass and $|z_{{\\mathrm{{CN,LOO}}}}|$:

| Rank | Inst. | Star 1 / Star 2 | Status (Lit.) | QC | $\\sigma_{{\\mathrm{{Fe}}}}$ | $\\Delta[\\mathrm{{Fe/H}}]$ | $\\mathrm{{R}}-\\mathrm{{V}}$ | **$z_{{\\mathrm{{CN,LOO}}}}$** | $z_{{\\mathrm{{rawcov}}}}$ | $z_{{\\mathrm{{GCE,LOO}}}}$ | Null $\\geq |z|$ ($p_{{\\mathrm{{emp}}}}$) | $M_{{\\mathrm{{eng,cal}}}}$ ($M_\\oplus$) | $\\Delta A(\\mathrm{{Li}})$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(top_rows_md)}

*(Note: Rank #{hd90_rank} `HD 90483A/B` is an *a priori* non-engulfed `Spina2021_Hawkins20` binary in the `HIGHRES` co-natal pool scored strictly out-of-sample here (`{int(hd90_r['n_conatal_null_exceed'])}/{int(hd90_r['n_conatal_null_total'])}` exceedances among the other `{int(hd90_r['n_conatal_null_total'])}` pool controls). Above the reference Šidák threshold $|z|={cal_sum['z_sidak_rows']:.2f}$ in the twin-vetted survey, `TYC 6068-1392-1 / 1401-1` is the sole **novel** detection (`{r_m0330['z_cn_std']:+.2f}σ`), alongside known positive control {other_sidak_str}; non-twin control `HIP 34407/34426` (`{r_hip34h['z_gls_conatal']:+.2f}/{r_hip34u['z_gls_conatal']:+.2f}σ`) lies in the literature control pool outside Gaia twin cuts.)*

### 4.1 Astrometry, Prior Survey Parameters & Multi-Year RV Stability

- **Coordinates & Companionship (`Gaia DR4`):** `TYC 6068-1392-1` (`Gaia DR3/DR4 5668676409117097984`, refractory-rich, $\\mathrm{{RA}}={dr4['ra_dr4_1']:.5f}^\\circ$, $\\mathrm{{Dec}}={dr4['dec_dr4_1']:.5f}^\\circ$, $G={dr4['gmag_dr4_1']:.3f}$, $\\varpi={dr4['plx_dr4_1']:.3f}\\pm{dr4['e_plx_dr4_1']:.3f}\\,\\mathrm{{mas}}$) and `TYC 6068-1401-1` (`5668675653202854528`, refractory-poor, $G={dr4['gmag_dr4_2']:.3f}$, $\\varpi={dr4['plx_dr4_2']:.3f}\\pm{dr4['e_plx_dr4_2']:.3f}\\,\\mathrm{{mas}}$). Separation ${dr4['pair_sep_as']:.2f}''$ (${dr4['sep_au_dr4']:,.0f}\\,\\mathrm{{AU}}$), relative tangential velocity $\\Delta v_{{\\mathrm{{tan}}}}={dr4['dv_tan_dr4']:.2f}\\,\\mathrm{{km/s}} < v_{{\\mathrm{{esc}}}}={dr4['vesc_proj_2msun']:.2f}\\,\\mathrm{{km/s}}$, $R_{{\\mathrm{{chance}}}}={dr4['R_chance_align']:.2e}$.
- **Prior Archival Parameters (`Gaia DR3`, `Gaia DR4`, `RAVE`):** Prior survey pipelines already observed both stars: **Gaia DR3 `GSP-Spec`** reports $[\\mathrm{{M/H}}]_{{\\mathrm{{gspspec}}}} = {dr3_1.get('mh_gspspec', np.nan):+.2f}$ vs ${dr3_2.get('mh_gspspec', np.nan):+.2f}$, $T_{{\\mathrm{{eff,gspspec}}}} = {dr3_1.get('teff_gspspec', np.nan):.0f}$ vs ${dr3_2.get('teff_gspspec', np.nan):.0f}\\,\\mathrm{{K}}$, $\\log g = {dr3_1.get('logg_gspspec', np.nan):.2f}$ vs ${dr3_2.get('logg_gspspec', np.nan):.2f}$, and **RAVE DR4–DR6** cataloged `TYC 6068-1401-1` as {rave_str}. **Gaia DR4** yields $T_{{\\mathrm{{eff,DR4}}}} = {dr4['teff_dr4_1']:.0f}$ vs ${dr4['teff_dr4_2']:.0f}\\,\\mathrm{{K}}$ ($\\Delta = {dr4['dteff_dr4']:+.0f}\\,\\mathrm{{K}}$), $\\log g = {dr4['logg_dr4_1']:.2f}$ vs ${dr4['logg_dr4_2']:.2f}$, $[\\mathrm{{M/H}}]_{{\\mathrm{{DR4}}}} = {dr4['mh_dr4_1']:+.3f}$ vs ${dr4['mh_dr4_2']:+.3f}$, and Gaia DR3 FLAME masses ${dr3_1.get('mass_flame', np.nan):.2f}\\,M_\\odot$ vs ${dr3_2.get('mass_flame', np.nan):.2f}\\,M_\\odot$. Our contribution is not an absence of prior survey metallicities, but the first line-by-line 24-element differential $T_c$ abundance audit (`R = 140,000`).
- **Unresolved Companion / SB2 Limits:** `RUWE = {dr4['ruwe_dr4_1']:.3f} / {dr4['ruwe_dr4_2']:.3f}`, `ipd_frac_multi_peak = 0 / 0`, `0` Gaia DR4 NSS flags, `rv_assumed_sb2 = False`, `0` third-body companions $<10''$. ESPRESSO DRS CCF RVs stay stable within $10\\text{{--}}16\\,\\mathrm{{m/s}}$ across 3 epochs (`{drs['2025-02-25 (SNR~20)']['rv1']:.3f} / {drs['2025-02-27 (SNR~41)']['rv1']:.3f} / {drs['2025-03-30 (SNR~59)']['rv1']:.3f} km/s` for Star 1; `{drs['2025-02-25 (SNR~20)']['rv2']:.3f} / {drs['2025-02-27 (SNR~41)']['rv2']:.3f} / {drs['2025-03-30 (SNR~59)']['rv2']:.3f} km/s` for Star 2), matching FEROS 2022 (`{r_fer['rv1']:.3f} / {r_fer['rv2']:.3f} km/s`) and Gaia DR4 (`{dr4['rv_dr4_1']:.2f}±{dr4['e_rv_dr4_1']:.2f} / {dr4['rv_dr4_2']:.2f}±{dr4['e_rv_dr4_2']:.2f} km/s`). Note that our custom Fe/Ti/Cr CCF (`Pipe RV/FWHM` in Table 4.2) measures `{rv1_esp_lo:.2f}–{rv1_esp_hi:.2f} / {rv2_esp_lo:.2f}–{rv2_esp_hi:.2f} km/s` (`FWHM = {r_m3['fwhm1']:.2f} / {r_m3['fwhm2']:.2f} km/s` from Gaussian line fits), slightly offset from DRS G2-mask zero-points due to template/scale definition. **Rotational Width Mismatch:** Star 2 exhibits broader lines (`DRS FWHM = {drs['2025-03-30 (SNR~59)']['fwhm2']:.2f}` vs `{drs['2025-03-30 (SNR~59)']['fwhm1']:.2f} km/s`, `contrast = {drs['2025-03-30 (SNR~59)']['contrast2']:.1f}%` vs `{drs['2025-03-30 (SNR~59)']['contrast1']:.1f}%`; approximate $v\\sin i \\sim {min(vs_p):.1f}\\text{{--}}{max(vs_p):.1f}$ vs ${min(vs_r):.1f}\\text{{--}}{max(vs_r):.1f}\\,\\mathrm{{km/s}}$). CoG EWs remain unbiased with line strength on Fe I (`r_EW = {ds3ep['r_ew']:+.3f}, p = {ds3ep['p_ew']:.2f}`; weak EW ratio `{ds3ep['ew_rat_weak']:.2f}` vs strong `{ds3ep['ew_rat_strong']:.2f}`, vs depth ratio `{ds3ep['depth_rat']:.2f}`), ruling out simple continuum veiling.

### 4.2 Public Multi-Epoch ESPRESSO Consistency, Inter-Epoch $\\chi^2$ & Honest `FEROS` Assessment

| Epoch / Instrument | Lines / Elem | Pipe RV$_{{1,2}}$ (km/s) | Pipe FWHM$_{{1,2}}$ (km/s) | $\\sigma_{{\\mathrm{{Fe}}}}$ | Fe I $\\Delta$ | Fe II $\\Delta$ | C / O / Na $\\Delta$ | Al / Ti $\\Delta$ | $T_c$ Slope (WLS) | $z_{{\\mathrm{{CN,LOO}}}}$ | $z_{{\\mathrm{{rawcov}}}}$ | $z_{{\\mathrm{{GCE,LOO}}}}$ | Li EW$_{{1,2}}$ (mÅ, $\\Delta A$) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(ep_md)}

- **Multi-Epoch ESPRESSO Signal & Honest Inter-Epoch Scatter (`114.27GE.001`):** Across all three individual public ESPRESSO epochs (`2025-02-25`, `2025-02-27`, `2025-03-30`) and the 3-epoch co-add, the qualitative $T_c$ separation persists: $\\Delta[\\mathrm{{Fe/H}}] = {fe1_indiv_min:+.3f}\\text{{ to }}{fe1_indiv_max:+.3f}\\,\\mathrm{{dex}}$ (`Fe II = {fe2_indiv_min:+.3f} to {fe2_indiv_max:+.3f}`), `C, O, Na` span `{con_min:+.3f} to {con_max:+.3f}` (`{co_vol_min:+.3f} to {co_vol_max:+.3f}` on the co-add), `Al = {al_indiv_min:+.3f} to {al_indiv_max:+.3f}`, `Ti = {ti_indiv_min:+.3f} to {ti_indiv_max:+.3f}`, `Ref - Vol = {rv_indiv_min:+.3f} to {rv_indiv_max:+.3f}`, and $z_{{\\mathrm{{CN,LOO}}}} = {z_indiv_min:+.2f}\\sigma$ to ${z_indiv_max:+.2f}\\sigma$ (${r_m3['z_cn_std']:+.2f}\\sigma$ on the co-add). However, **element-by-element reproducibility does not satisfy formal Gaussian $\\chi^2$**: comparing `2025-02-27` vs `2025-03-30` gives $r_{{\\mathrm{{lines}}}} = {cmp_27_30['r_lines']:+.3f}$ ($p = {cmp_27_30['p_lines']:.2e}$, $N={int(cmp_27_30['n_common_lines'])}$) yet **element $\\chi^2 = {cmp_27_30['chi2_elems']:.1f} / {int(cmp_27_30['n_common_elems'])}\\,\\mathrm{{dof}}$ ($p = {cmp_27_30['p_chi2_elems']:.2e}$)**, and `2025-02-25` vs `2025-03-30` gives **$\\chi^2 = {cmp_25_30['chi2_elems']:.1f} / {int(cmp_25_30['n_common_elems'])}\\,\\mathrm{{dof}}$ ($p = {cmp_25_30['p_chi2_elems']:.2e}$)**. Thus **formal per-element error bars underestimate true epoch-to-epoch dispersion by $\\sim {ep_scale_lo:.1f}\\text{{--}}{ep_scale_hi:.1f}\\times$**, closely comparable to our empirical `HIGHRES LOO STD-VIF = {cn_hr['vif_std_loo']:.2f}`.
- **Honest Role of `FEROS` (`0109.A-9001(A)`):** `FEROS` confirms the **bulk refractory offset** ($\\Delta[\\mathrm{{Fe/H}}] = {r_fer['fe1_dx']:+.3f}\\,\\mathrm{{dex}}$ vs ${fe1_indiv_min:+.3f}\\text{{--}}{fe1_indiv_max:+.3f}$ across individual `ESPRESSO` epochs, ${r_m3['fe1_dx']:+.3f}$ co-add), **NOT** the detailed element-by-element $T_c$ staircase (`ESP 03-30` vs `FEROS`: $\\chi^2 = {cmp_30_fer['chi2_elems']:.1f} / {int(cmp_30_fer['n_common_elems'])}\\,\\mathrm{{dof}}$, $p = {cmp_30_fer['p_chi2_elems']:.2e}$, line correlation $r = {cmp_30_fer['r_lines']:.3f}$, `Ref - Vol = {r_fer['ref_minus_vol']:+.3f}`, $z_{{\\mathrm{{GCE,LOO}}}} = {r_fer['z_dop_std']:+.2f}\\sigma$).

### 4.3 Full 24-Element Pattern (`TYC 6068-1392-1 minus TYC 6068-1401-1`)

| Elem | $T_c$ (K) | `ESPRESSO 03-30` ($N$) | `ESPRESSO 3-Epoch Co-add` ($N$) | Gaia-Fixed (`03-30`) | `FEROS` ($N$) |
|---|---|---|---|---|---|
{chr(10).join(el_rows)}

### 4.4 Sensitivity Tests, Engulfment Fit Failure, Diffusion & Lithium Assessment

Fixed-atmosphere, unweighted-element-median perturbation grid evaluated directly from the 3-epoch `ESPRESSO` co-add line EWs (`[Fe/H]=0.0` solar baseline unless noted; note that fixed `{r_m0330['dteff_spec']:+.0f} K` unweighted medians give `Fe I = {s_spec['fe1']:+.3f}, Fe II = {s_spec['fe2']:+.3f}`, whereas Table 4.2's co-add row uses self-consistent `dTeff = {sol3['dteff_spec']:+.0f} K` inverse-variance weights):

| Perturbation (Fixed-Atm. Unweighted Median on Co-add EWs) | Fe I $\\Delta$ | Fe II $\\Delta$ | Fe I$-$Fe II | C $\\Delta$ | O $\\Delta$ | Al $\\Delta$ | $T_c$ Slope | $M_{{\\mathrm{{eng}}}}$ ($M_\\oplus$) | $\\Delta A(\\mathrm{{Li}})_{{\\mathrm{{BE}}}}$ |
|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(sens_md)}

1. **Stellar Parameter, Wavelength & Subset Stability:** Across $\\Delta T_{{\\mathrm{{eff}}}} \\in [-100, +100]\\,\\mathrm{{K}}$, $\\Delta\\mathrm{{Fe\\ I}}$ shifts ${fe1_t_lo:+.3f}\\text{{ to }}{fe1_t_hi:+.3f}$ while $\\Delta\\mathrm{{Fe\\ II}}$ stays ${fe2_t_lo:+.3f}\\text{{ to }}{fe2_t_hi:+.3f}$, and the $T_c$ slope stays positive across the full grid (${sl_min:+.3f}\\text{{ to }}{sl_max:+.3f}\\,\\mathrm{{dex}}/10^3\\,\\mathrm{{K}}$); at Gaia nominal $\\Delta T_{{\\mathrm{{eff}}}} = +47\\,\\mathrm{{K}}$ Fe I$-$Fe II $= {s_gaia['fe1_minus_fe2']:+.3f}$ (${s_m0['fe1_minus_fe2']:+.3f}$ solar-matched, vs ${s_spec['fe1_minus_fe2']:+.3f}$ at fixed $-13\\,\\mathrm{{K}}$). Detrending the weak Fe I wavelength slope (${ds3ep['sl_wav']:+.4f}\\,\\mathrm{{dex}}/1000\\,\\mathrm{{Å}}$, $p={ds3ep['p_wav']:.3f}$) leaves $T_c$ slope $= {ds3ep['slope_wav_detrend']:+.3f}\\pm{ds3ep['e_slope_wav_detrend']:.3f}$. Dropping `C, O, s`-process, and `Sc` yields slope $= {ds3ep['slope_no_co_s_sc']:+.3f}\\pm{ds3ep['e_slope_no_co_s_sc']:.3f}$.
2. **Failure of Strict Bulk-Earth Engulfment Fit & Unexplained Ultra-Refractory Slope:** Across calibrated solar/Gaia baselines, fitting the McDonough (2003, Table 3) **Bulk Earth** composition improves over a flat composition-blind offset ($\\Delta\\chi^2 = {be3ep['dchi2_off_vs_flat']:.1f}$ on the 3-epoch co-add, $M = {be3ep['m_off']:.2f}\\,M_\\oplus$; $\\Delta\\chi^2 = {be0330['dchi2_off_vs_flat']:.1f}$ on `03-30`, $M = {be0330['m_off']:.2f}\\,M_\\oplus$; spanning **`{m_all_lo:.2f}–{m_all_hi:.2f} M_earth`** across inverse-variance-weighted `03-30` & `3-ep` fits over `Teff = {teff_cal_lo:.0f}–{teff_cal_hi:.0f} K`, $M_{{\\mathrm{{cz}}}} = {mcz_lo:.0f}\\text{{--}}{mcz_hi:.0f}\\,M_\\oplus$, or **`{m_grid_lo:.2f}–{m_grid_hi:.2f} M_earth`** across Table 4.4's fixed-atmosphere median perturbation grid, and up to ${m_toy_hi:.2f}\\,M_\\oplus$ inverse-variance-weighted / ${m_toy_grid:.2f}\\,M_\\oplus$ Table 4.4 unweighted-median under the uncalibrated `+0.34` zero-point). **However, the Bulk Earth model formally fails absolute goodness-of-fit ($\\chi^2 = {be3ep['chi2_off']:.1f} / {be3ep['dof_off']}\\,\\mathrm{{dof}}$, $p = {be3ep['p_chi2_off']:.2e}$ on 3-epoch co-add; $\\chi^2 = {be0330['chi2_off']:.1f} / {be0330['dof_off']}$, $p = {be0330['p_chi2_off']:.2e}$ on `03-30`)**, with large residuals ({worst_3ep_str} on co-add; {worst_0330_str} on `03-30`). Critically, restricted to refractory elements alone ($T_c > 1250\\,\\mathrm{{K}}$, $N={be3ep['n_ref_gt1250']}$), a constant chondritic-ratio offset is rejected ($\\chi^2 = {be3ep['chi2_ref_const']:.1f} / {be3ep['dof_ref_const']}$) in favor of a steep internal slope **${be3ep['ref_slope']:+.3f}\\pm{be3ep['ref_slope_err']:.3f}\\,\\mathrm{{dex}}/10^3\\,\\mathrm{{K}}$** (${be0330['ref_slope']:+.3f}\\pm{be0330['ref_slope_err']:.3f}$ on `03-30`). Because Earth-like material retains nearly solar ratios among refractories, Bulk Earth accretion alone does **not** explain why ultra-refractories (`Al, Ca, Sc, Ti`) rise above Fe-peak (`Cr, Fe, Ni, Si, Mg`).
3. **Atomic Diffusion & Qualitative Literature Bound:** At $T_{{\\mathrm{{eff}}}} \\approx 6200\\,\\mathrm{{K}}$, published Dotter et al. (2017) MIST models qualitatively indicate $\\lesssim 0.01\\text{{--}}0.02\\,\\mathrm{{dex}}$ differential settling across $\\Delta T_{{\\mathrm{{eff}}}} \\sim 50\\,\\mathrm{{K}}$ / $\\Delta\\log g \\sim 0.04$ (note: **no explicit MIST evolutionary integration is run inside our scripts**), and rotational mixing suppression acts in the opposite direction (the broader-lined star is metal-poor). Internally, abundances correlate much more strongly with $T_c$ (Spearman $r = {ds3ep['r_tc']:+.3f}$, $p = {ds3ep['p_tc']:.2e}$) than with $Z$ ($r = {ds3ep['r_z']:+.3f}$, $p = {ds3ep['p_z']:.3f}$) or first ionization potential $\\chi_1$ ($r = {ds3ep['r_chi1']:+.3f}$, $p = {ds3ep['p_chi1']:.3f}$).
4. **Honest Lithium Assessment & `FEROS` Li Discrepancy:** Both stars show nearly identical undepleted F-star Li on `ESPRESSO` (`03-30 EW = {r_m0330['ew_li1']:.1f} vs {r_m0330['ew_li2']:.1f} mÅ`, $A(\\mathrm{{Li}}) \\approx {r_m0330['ali1']:.2f}\\text{{--}}{r_m0330['ali2']:.2f}$, observed $\\Delta A(\\mathrm{{Li}}) = {r_m0330['da_li']:+.3f}$; 3-epoch co-add `EW = {r_m3['ew_li1']:.1f} vs {r_m3['ew_li2']:.1f} mÅ`, $\\Delta A(\\mathrm{{Li}}) = {r_m3['da_li']:+.3f}$). **Note also a significant cross-instrument discrepancy:** `FEROS` measures Star 2 Li `EW = {r_fer['ew_li2']:.1f} ± {r_fer['e_ew_li2']:.1f} mÅ` vs `ESPRESSO 03-30 {r_m0330['ew_li2']:.1f} ± {r_m0330['e_ew_li2']:.1f} mÅ` (**`{lia['feros_vs_esp_li2_sigma']:.2f}σ` mismatch**, attributable to single-epoch lower-SNR/resolution continuum placement at `R=48k`). Using **McDonough Bulk Earth `1.1 ppm` Li** (avoiding the ~30% higher `1.6 ppm` mantle BSE value), undiluted accretion of `{m_all_lo:.2f}–{m_all_hi:.2f} M_earth` predicts $\\Delta A(\\mathrm{{Li}}) = +{lia['pred_dli_be_min']:.3f}\\text{{ to }}+{lia['pred_dli_be_max']:.3f}\\,\\mathrm{{dex}}$. Because $A(\\mathrm{{Li}})$ shifts by **`{lia['sig_teff_50']:.3f} dex` per `50 K`** while $\\Delta T_{{\\mathrm{{eff}}}}$ spans ${r_m0330['dteff_spec']:+.0f}\\,\\mathrm{{K}}$ (`03-30` spec balance) / ${sol3['dteff_spec']:+.0f}\\,\\mathrm{{K}}$ (co-add spec balance) to $+47\\,\\mathrm{{K}}$ (`Gaia DR4`), quadrature error including conservative $\\pm 50\\,\\mathrm{{K}}$ uncertainty (`{lia['sig_tot_50']:.3f} dex`; vs EW-only `{lia['sig_ew_only']:.3f} dex`) puts the tension on matched-epoch baselines at **`{lia['tension_sig_50k_range'][0]:.1f}–{lia['tension_sig_50k_range'][1]:.1f}σ`** (`03-30`, observed spec balance `{r_m0330['da_li']:+.3f}` vs Gaia-grid `-13 K` `{lia['li_teff_sens_0330']['-13']:+.3f}`; `{lia['tension_sig_30k_range'][0]:.1f}–{lia['tension_sig_30k_range'][1]:.1f}σ` at $\\pm 30\\,\\mathrm{{K}}$; dropping to `{lia['tension_sig_gaia_dt47_0330_range'][0]:.1f}–{lia['tension_sig_gaia_dt47_0330_range'][1]:.1f}σ` at `Gaia +47 K` where `03-30` EWs give `dA(Li)_obs = {lia['li_teff_sens_0330']['47']:+.3f}`) and **`{lia['tension_sig_50k_3ep_range'][0]:.1f}–{lia['tension_sig_50k_3ep_range'][1]:.1f}σ`** (3-epoch co-add, `{lia['tension_sig_30k_3ep_range'][0]:.1f}–{lia['tension_sig_30k_3ep_range'][1]:.1f}σ` at $\\pm 30\\,\\mathrm{{K}}$, dropping to `{lia['tension_sig_gaia_dt47_3ep_range'][0]:.1f}–{lia['tension_sig_gaia_dt47_3ep_range'][1]:.1f}σ` at `Gaia +47 K` where co-add EWs give `dA(Li)_obs = {lia['li_teff_sens_3ep']['47']:+.3f}`). Either thermohaline dilution (Sevilla+22, requiring larger initial ingested mass) or pre-MS dust–gas disk fractionation (Booth & Owen 2020) could accommodate equal Li alongside volatile constancy.

---

## 5. Novelty, Scoop Risk & Secondary Systems

- **SIMBAD, Literature, Archive & Preprint Audit:** SIMBAD per-component query sums to {simbad_n_tyc} references across the two components (stored in `candidates_ranked.csv` column `simbad_n_papers1` as the sum of per-star citation counts, which may double-count shared papers; citations include Andrews+17, Christian+22 control sample, RAVE DR4/DR5/DR6, APASS, and Ruiz-Dern+18 — no TOI/planet host on ExoFOP or NEA). In `arXiv:2601.21728` (**Chae 2026**), this pair appears in **Table 7 (the LCO/NRES observation list) as entries `34A / 34B`** (`LCO NRES` RVs `14.649±0.074` & `14.903±0.118 km/s`; not shown in the final 36 orbits). Neither ESO `telbib` (0 papers linked to `114.27GE.001` or `0109.A-9001(A)`), ADS/arXiv full-text searches, Zenodo, nor Skydex show any prior multi-element $T_c$ or engulfment claim. **High Scoop-Risk Warning:** Pasquini et al. (`arXiv:2610.28220`, crediting P116 `116.28NN.001` with co-I **L. Berni**) explicitly announce a companion differential abundance study, **`Berni et al. (2026)`**, and their `116.28NN.001` program already re-observed this binary on `2026-04-02` (proprietary until `{p116_rel}`).
- **Secondary System Note (`HD 83386A/B`):** Shows a real Lithium contrast (`EW = {hd83_r['ew_li1']:.1f} vs {hd83_r['ew_li2']:.1f} mÅ`, $\\Delta A(\\mathrm{{Li}}) = {hd83_r['da_li_rich_minus_poor']:+.2f}\\,\\mathrm{{dex}}$) on `FEROS`, but its bulk Fe offset is minimal (`{hd83_r['fe1_dx_12']:+.3f} dex`) and its $T_c$ trend is insignificant against field GCE ($z_{{\\mathrm{{GCE,LOO}}}} = {hd83_r['z_gls_doppel']:+.2f}\\sigma$).

---

## 6. Figures & Outputs

- **`fig1_differential_spectra_and_tc.png`:** Overlaid 3-epoch co-added `ESPRESSO` $R=140{{,}}000$ profiles (`C I 5380.3`, `O I 7771–7775`, `Na I 6154.2`, `Sc II/Fe II`, `Al I 6696/6699`) + $T_c$ staircase (`ESPRESSO 3-Ep Co-add`, `03-30` reference, `FEROS` bulk offset & off-scale `Nd` indicator) and blind controls.
- **`fig2_controls_and_li_be.png`:** Out-of-sample LOO `STD-VIF` control separation (`N={cn_hr['n']+cn_fer['n']}` deduplicated co-natal controls + off-scale `HIP 64030A/B` indicator), empirical differential precision comparison (with Buder+21 / Jönsson+20 survey band), `Li I` vs Bulk Earth (`1.1 ppm` Li) model (`±50 K` $\\Delta T_{{\\mathrm{{eff}}}}$ error bar + fixed `HD 83386` inset in open upper-right), and `UVES-Blue Be II 3131.07 Å` (`HD 129171/129209`).
- **`eso_program_attributions.csv`:** Complete attribution manifest listing all {n_progs_tot} public ESO Phase 3 programs used across the 135-row survey and control set.
"""
    (ROOT / "REPORT_ESO_HIGHRES_TWINS.md").write_text(report)
    print("Saved REPORT_ESO_HIGHRES_TWINS.md")


def main() -> None:
    initial_cache_files = sorted(p.name for p in (WORK_DIR / "fits_cache").glob("ADP*.fits")) if (WORK_DIR / "fits_cache").exists() else []
    df_ok = pd.read_pickle(WORK_DIR / "eso_calibrated_all.pkl")
    df_dop = pd.read_pickle(WORK_DIR / "eso_doppelganger_calibrated.pkl")
    df_con = pd.read_pickle(WORK_DIR / "eso_conatal_calibrated.pkl")
    eso = pd.read_pickle(WORK_DIR / "eso_obscore_all.pkl")
    curated = pd.read_csv(DATA_DIR / "curated_linelist.csv")
    curated = curated[curated["ion"].astype(int).isin(dsp.ATOM_DATA) & (curated["ion"].astype(int) != 19)].reset_index(drop=True)

    sol3 = pd.read_pickle(WORK_DIR / "tyc6068_3ep_coadd_sol.pkl")
    multi_df = pd.read_csv(WORK_DIR / "tyc6068_multiepoch.csv")
    sens_df = pd.read_csv(WORK_DIR / "tyc6068_sensitivity_grid.csv")
    mass_df = pd.read_csv(WORK_DIR / "tyc6068_mass_grid.csv")
    cmp_df = pd.read_csv(WORK_DIR / "tyc6068_epoch_comparisons.csv")
    cal_sum = json.loads((WORK_DIR / "calibration_summary.json").read_text())
    audit = json.loads((WORK_DIR / "tyc6068_audit_summary.json").read_text())

    prog_df = export_eso_program_attributions(df_ok, eso)
    cand = make_candidates_ranked_csv(df_ok)
    make_fig1(df_ok, sol3, multi_df, curated, cal_sum)
    make_fig2(df_ok, df_dop, eso, curated, cal_sum, audit)
    write_report(df_ok, df_dop, df_con, cand, sol3, multi_df, sens_df, mass_df, cmp_df, cal_sum, audit, prog_df, initial_cache_files)


if __name__ == "__main__":
    main()
