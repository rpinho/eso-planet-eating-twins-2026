#!/usr/bin/env python3
"""
Step 4:
  1. Build N ~ 84 same-instrument unrelated field doppelganger pairs from our
     cached ESO Phase 3 spectra and measure them with the Step-3 differential pipeline
     -> GCE background calibration.
  2. Build an unbiased co-natal calibration pool strictly from a priori non-engulfed
     unique literature binaries (zero outcome cuts on |Fe| or |z_tc| and deduplicated on
     spectrum IDs) -> self-consistent relative+global (Sigma_rel + sigma0^2 1 1^T) AND
     unsubtracted raw (Sigma_raw) Ledoit-Wolf shrunk GLS covariances.
  3. Calibrate conservative over-dispersion Variance Inflation Factors (both STD-VIF
     and MAD-VIF) and empirical rank exceedance bounds (avoiding uncalibrated tail
     extrapolation).
  4. Audit Positive & Negative Literature Controls cleanly across instruments and run
     SIMBAD TAP bibliography checks (excluding planet objects 'Pl' from stellar IDs).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import importlib.util
import json
import io
import multiprocessing as mp
import os
import pathlib
import re
import time
import numpy as np
import pandas as pd
import pyvo
from scipy import stats

import diff_spec_physics as dsp
import spec_measure as sm
import diff_spec_solver as dss

WORK_DIR = pathlib.Path("work")
DATA_DIR = pathlib.Path("data")
LIT_DIR = pathlib.Path(os.environ.get("ESO_TWINS_LIT_DIR", "literature"))

spec_03 = importlib.util.spec_from_file_location("run03", "03_run_eso_diff_spectroscopy.py")
m03 = importlib.util.module_from_spec(spec_03)
spec_03.loader.exec_module(m03)

CORE_ELEMS = ["C", "Na", "Mg", "Al", "Si", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Zn", "Ba", "Y"]
# Primary discovery pair TYC 6068-1392-1 / TYC 6068-1401-1 strictly excluded from field doppelganger null pool
EXCLUDE_DOPPEL_SIDS = {5668676409117097984, 5668675653202854528}


def load_comprehensive_literature_index(lit_dir: pathlib.Path = LIT_DIR) -> dict:
    """Load Gaia IDs, pair keys, and coordinates from all local catalogs & arXiv tables."""
    lit_res = pd.read_pickle(WORK_DIR / "literature_pairs_resolved.pkl")
    lit_res["pair_key"] = [
        f"{min(int(a), int(b))}_{max(int(a), int(b))}"
        for a, b in zip(lit_res["source_id1"], lit_res["source_id2"])
    ]
    pair_map = {}
    star_ids = set()
    for _, r in lit_res.iterrows():
        pk = r["pair_key"]
        star_ids.update([int(r["source_id1"]), int(r["source_id2"])])
        prev = pair_map.get(pk)
        if prev is None:
            pair_map[pk] = {"paper": str(r["paper"]), "label": str(r["pair_label"]), "engulf": bool(r["engulf_claimed"])}
        else:
            p = prev["paper"] if str(r["paper"]) in prev["paper"] else f"{prev['paper']};{r['paper']}"
            pair_map[pk] = {"paper": p, "label": prev["label"], "engulf": prev["engulf"] or bool(r["engulf_claimed"])}

    # Liu+24 table s2
    txt_l = (lit_dir / "liu2024_vizier.tsv").read_text(errors="ignore")
    t2 = [b for b in txt_l.split("#Table\t")[1:] if "tables2" in b.splitlines()[0]][0]
    ls = [l for l in t2.splitlines() if l and not l.startswith("#")][1:]
    liu2 = pd.read_csv(io.StringIO("\n".join([ls[0]] + ls[3:])), sep="\t", dtype={"ID1": "Int64", "ID2": "Int64"})
    for _, r in liu2.iterrows():
        if pd.notna(r["ID1"]) and pd.notna(r["ID2"]):
            a, b = int(r["ID1"]), int(r["ID2"])
            star_ids.update([a, b])
            pk = f"{min(a, b)}_{max(a, b)}"
            if pk not in pair_map:
                pair_map[pk] = {"paper": "Liu2024", "label": f"Liu24_Pair{int(r['Pair'])}", "engulf": False}

    # Spina+21 VizieR tabled2 coordinates + names
    sp_txt = (lit_dir / "spina2021_vizier.tsv").read_text(errors="ignore")
    tb2 = [b for b in sp_txt.split("#Table\t")[1:] if "tabled2" in b.splitlines()[0]][0]
    ls2 = [l for l in tb2.splitlines() if l and not l.startswith("#")][1:]
    sp2 = pd.read_csv(io.StringIO("\n".join([ls2[0]] + ls2[3:])), sep="\t")
    sp2_coords = list(zip(sp2["Star"].astype(str).str.strip(), sp2["RAdeg"].astype(float), sp2["DEdeg"].astype(float)))

    # arXiv:2603.18603 Table A1
    t_2603_path = lit_dir / "2603.18603/tableA1.tex"
    rows_2603 = []
    if t_2603_path.exists():
        for ln in t_2603_path.read_text(errors="ignore").splitlines():
            if ln.startswith("WB"):
                ps = [p.strip() for p in ln.split("&")]
                rows_2603.append((ps[0], float(ps[2]), float(ps[3])))

    arxiv_ids = {}
    for d in sorted(glob.glob(str(lit_dir / "*/"))):
        tag = pathlib.Path(d).name
        gset = set()
        for fn in glob.glob(d + "*.tex") + glob.glob(d + "*.dat") + glob.glob(d + "*.tsv"):
            gset.update(int(x) for x in re.findall(r"\b(\d{17,19})\b", pathlib.Path(fn).read_text(errors="ignore")))
        if gset:
            arxiv_ids[tag] = gset

    return {
        "pair_map": pair_map,
        "star_ids": star_ids,
        "sp2_coords": sp2_coords,
        "rows_2603": rows_2603,
        "arxiv_ids": arxiv_ids,
    }


def _doppel_worker(task_tuple):
    r_d, eso_meta_sub, curated, mask_waves, mask_weights = task_tuple
    return m03.analyze_one_pair(r_d, eso_meta_sub, curated, mask_waves, mask_weights)


def build_and_run_doppelgangers(
    df_ok: pd.DataFrame,
    eso_meta: dict,
    curated: pd.DataFrame,
    mask_waves: np.ndarray,
    mask_weights: np.ndarray,
    n_target: int = 64,
    workers: int = 6,
    refresh: bool = False,
) -> pd.DataFrame:
    cache = WORK_DIR / "eso_doppelganger_results.pkl"
    if cache.exists() and not refresh:
        return pd.read_pickle(cache)

    pool_stars = []
    seen = set()
    clean_base = df_ok[
        (df_ok["sb2_max"] < 0.16)
        & (df_ok["fwhm_1"] < 18.0)
        & (df_ok["fwhm_2"] < 18.0)
        & (df_ok["n_clean_lines"] >= 60)
    ]
    for _, r in clean_base.iterrows():
        inst = str(r["instrument"])
        pk = str(r["pair_key"])
        for tag, dps_col, teff_c, logg_c, feh_val, res_c, snr_c in [
            ("1", "spec_opt_dps1", "teff_1_spec", "logg_1_spec", float(r["feh_B_spec"]) + float(r["fe1_dx_12"]), "spec_res_1", "cont_snr_1"),
            ("2", "spec_opt_dps2", "teff_dr4_2", "logg_dr4_2", float(r["feh_B_spec"]), "spec_res_2", "cont_snr_2"),
        ]:
            sid = int(r[f"source_id{tag}"])
            k = (inst, sid)
            if sid in EXCLUDE_DOPPEL_SIDS or k in seen or r[snr_c] < 45.0:
                continue
            dps = list(r[dps_col])
            if not dps or not all((WORK_DIR / f"fits_cache/{dp}.fits").exists() for dp in dps):
                continue
            seen.add(k)
            pool_stars.append({
                "instrument": inst,
                "source_id": sid,
                "pair_key_orig": pk,
                "dps": dps,
                "teff": float(r[teff_c]),
                "logg": float(r[logg_c]),
                "feh": float(feh_val),
                "spec_res": float(r[res_c]) if np.isfinite(r[res_c]) else 50000.0,
                "cont_snr": float(r[snr_c]),
                "fwhm": float(r[f"fwhm_{tag}"]),
            })

    sp_df = pd.DataFrame(pool_stars)
    print(f"Doppelganger star pool: {len(sp_df)} unique stars across {sp_df.groupby('instrument').size().to_dict()}", flush=True)

    cand_pairs = []
    for inst, grp in sp_df.groupby("instrument"):
        rows = grp.to_dict("records")
        inst_pairs = []
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if a["pair_key_orig"] == b["pair_key_orig"]:
                    continue
                if abs(a["teff"] - b["teff"]) > 160.0:
                    continue
                if abs(a["logg"] - b["logg"]) > 0.22:
                    continue
                if abs(a["feh"] - b["feh"]) > 0.14:
                    continue
                if abs(a["spec_res"] - b["spec_res"]) / max(a["spec_res"], b["spec_res"], 1.0) > 0.25:
                    continue
                if max(a["fwhm"], b["fwhm"]) / max(min(a["fwhm"], b["fwhm"]), 0.5) > 1.32:
                    continue
                dist = np.hypot((a["teff"] - b["teff"]) / 80.0, (a["feh"] - b["feh"]) / 0.08)
                inst_pairs.append((dist, a, b))
        inst_pairs.sort(key=lambda x: x[0])
        take = min(len(inst_pairs), max(14, n_target // 3))
        used_cnt = {}
        kept = 0
        for _, a, b in inst_pairs:
            if used_cnt.get(a["source_id"], 0) >= 3 or used_cnt.get(b["source_id"], 0) >= 3:
                continue
            used_cnt[a["source_id"]] = used_cnt.get(a["source_id"], 0) + 1
            used_cnt[b["source_id"]] = used_cnt.get(b["source_id"], 0) + 1
            cand_pairs.append({
                "instrument": inst,
                "pair_key": f"DOP_{a['source_id']}_{b['source_id']}",
                "source_id1": a["source_id"],
                "source_id2": b["source_id"],
                "target1": f"DOP1_{a['source_id']}",
                "target2": f"DOP2_{b['source_id']}",
                "all_dps_1": a["dps"],
                "all_dps_2": b["dps"],
                "teff_use_1": a["teff"],
                "teff_use_2": b["teff"],
                "logg_dr4_1": a["logg"],
                "logg_dr4_2": b["logg"],
                "mh_dr4_1": a["feh"],
                "mh_dr4_2": b["feh"],
                "pair_sep_as": 9999.0,
                "sample_role": "doppelganger",
            })
            kept += 1
            if kept >= take:
                break

    print(f"Selected {len(cand_pairs)} unrelated field doppelganger pairs; running Step-3 pipeline...", flush=True)
    tasks = []
    for r_d in cand_pairs:
        sub_ids = sorted(set(r_d["all_dps_1"] + r_d["all_dps_2"]))
        meta_sub = {dp: eso_meta[dp] for dp in sub_ids if dp in eso_meta}
        tasks.append((r_d, meta_sub, curated, mask_waves, mask_weights))

    out = []
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(workers, max(len(tasks), 1)), mp_context=ctx) as ex:
        futs = [ex.submit(_doppel_worker, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None and res.get("status") == "ok":
                out.append(res)
    df_dop = pd.DataFrame(out)
    df_dop.to_pickle(cache)
    print(f"Doppelganger benchmark complete: {len(df_dop)}/{len(cand_pairs)} ok in {time.time()-t0:.1f}s", flush=True)
    return df_dop


def compute_empirical_covariance(
    df_pool: pd.DataFrame,
    mode: str = "rel_global",
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Build empirical per-element scatter & Ledoit-Wolf-style shrunk inter-element
    error correlation matrix from calibration pairs:
      - mode="rel_global": subtract symmetric median across ALL CORE_ELEMS per pair
        to isolate relative [X/M] errors. In GLS with a fitted intercept column 1,
        regression contrasts satisfy c^T 1 = 0, so relative covariance alone
        determines the slope variance identically to adding any common-mode sigma0^2 1 1^T.
      - mode="raw": compute scatter and correlation directly on unsubtracted dx_spec.
    """
    mat = np.full((len(df_pool), len(CORE_ELEMS)), np.nan)
    for i, r in enumerate(df_pool.itertuples()):
        ed = r.elems_dict
        if mode == "rel_global":
            vals_all = [ed[e]["dx_spec"] for e in CORE_ELEMS if e in ed]
            base = float(np.median(vals_all)) if vals_all else 0.0
        elif mode == "raw":
            base = 0.0
        else:
            raise ValueError(f"Unknown mode={mode}")
        for j, el in enumerate(CORE_ELEMS):
            if el in ed:
                mat[i, j] = ed[el]["dx_spec"] - base

    stds = []
    for j, el in enumerate(CORE_ELEMS):
        v = mat[:, j]
        v = v[np.isfinite(v)]
        mad = 1.4826 * float(np.median(np.abs(v - np.median(v)))) if len(v) >= 5 else 0.04
        std_r = float(np.std(v, ddof=1)) if len(v) >= 5 else 0.04
        stds.append({"elem": el, "tc": dss.TC_LODDERS03[el], "n_cal": len(v), "mad_dex": mad, "std_dex": std_r})
    df_elem_noise = pd.DataFrame(stds)

    n_e = len(CORE_ELEMS)
    corr = np.eye(n_e)
    for a in range(n_e):
        for b in range(a + 1, n_e):
            ok = np.isfinite(mat[:, a]) & np.isfinite(mat[:, b])
            if np.sum(ok) >= 10:
                va, vb = mat[ok, a], mat[ok, b]
                ma = max(1.4826 * float(np.median(np.abs(va - np.median(va)))), 1e-4)
                mb = max(1.4826 * float(np.median(np.abs(vb - np.median(vb)))), 1e-4)
                keep = (np.abs(va - np.median(va)) < 4.0 * ma) & (np.abs(vb - np.median(vb)) < 4.0 * mb)
                if np.sum(keep) >= 8:
                    c_ab = float(np.corrcoef(va[keep], vb[keep])[0, 1])
                    if np.isfinite(c_ab):
                        corr[a, b] = corr[b, a] = 0.65 * c_ab
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 0.15)
    R_psd = (eigvecs * eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(R_psd))
    R_psd = R_psd / np.outer(d, d)
    return R_psd, df_elem_noise["mad_dex"].to_numpy(), df_elem_noise


def eval_gls_and_chi2(ed: dict, R_psd: np.ndarray, elem_floors: np.ndarray) -> dict:
    """
    Evaluate GLS Tc slope using the shrunk empirical covariance Cov = R_psd * outer(sig, sig),
    where sig combines the pair's measured line-by-line error with 0.65 * elem_floors.
    """
    idxs = [j for j, el in enumerate(CORE_ELEMS) if el in ed]
    if len(idxs) < 6:
        return {"gls_slope": np.nan, "gls_err": np.nan, "z_gls": np.nan}
    dx = np.array([ed[CORE_ELEMS[j]]["dx_spec"] for j in idxs])
    sig = np.array([max(ed[CORE_ELEMS[j]]["err"], 0.65 * elem_floors[j]) for j in idxs])
    tcs = np.array([dss.TC_LODDERS03[CORE_ELEMS[j]] / 1000.0 for j in idxs])
    R_sub = R_psd[np.ix_(idxs, idxs)]
    Cov = R_sub * np.outer(sig, sig)
    try:
        Cov_inv = np.linalg.inv(Cov)
    except np.linalg.LinAlgError:
        Cov_inv = np.diag(1.0 / sig**2)
    X = np.column_stack([np.ones(len(tcs)), tcs])
    XtCi = X.T @ Cov_inv
    beta_cov = np.linalg.inv(XtCi @ X)
    beta = beta_cov @ (XtCi @ dx)
    slope = float(beta[1])
    e_slope = float(np.sqrt(beta_cov[1, 1]))
    return {"gls_slope": slope, "gls_err": e_slope, "z_gls": slope / max(e_slope, 1e-6)}


def compute_loo_gls_stats(df_sub: pd.DataFrame, mode: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Compute strict out-of-sample Leave-One-Out (LOO) raw GLS z-scores on df_sub
    by rebuilding the covariance matrix without each pair i before scoring pair i.
    Returns (z_in_sample, z_loo_out_of_sample, summary_dict).
    """
    R_full, fl_full, df_noise = compute_empirical_covariance(df_sub, mode=mode)
    z_in = np.array([eval_gls_and_chi2(r.elems_dict, R_full, fl_full)["z_gls"] for r in df_sub.itertuples()])
    sub_rst = df_sub.reset_index(drop=True)
    z_loo = np.empty(len(sub_rst))
    for i in range(len(sub_rst)):
        tr = sub_rst.drop(index=i)
        Ri, fi, _ = compute_empirical_covariance(tr, mode=mode)
        z_loo[i] = eval_gls_and_chi2(sub_rst.iloc[i]["elems_dict"], Ri, fi)["z_gls"]
    z_in_c = z_in[np.isfinite(z_in)]
    z_loo_c = z_loo[np.isfinite(z_loo)]
    stats_d = {
        "n": int(len(z_loo_c)),
        "vif_std_in": float(max(1.0, np.std(z_in_c, ddof=1))),
        "vif_mad_in": float(max(1.0, 1.4826 * np.median(np.abs(z_in_c - np.median(z_in_c))))),
        "vif_std_loo": float(max(1.0, np.std(z_loo_c, ddof=1))),
        "vif_mad_loo": float(max(1.0, 1.4826 * np.median(np.abs(z_loo_c - np.median(z_loo_c))))),
        "max_abs_in": float(np.max(np.abs(z_in_c))),
        "max_abs_loo": float(np.max(np.abs(z_loo_c))),
        "med_mad_dex": float(np.median(df_noise["mad_dex"])),
    }
    return z_in, z_loo, stats_d


def simbad_novelty_query(candidates_df: pd.DataFrame) -> pd.DataFrame:
    """Query SIMBAD TAP for both stars via Gaia DR3 ID (+ cone fallback, excluding Pl entries)."""
    if len(candidates_df) == 0:
        return pd.DataFrame()
    svc = pyvo.dal.TAPService("https://simbad.cfa.harvard.edu/simbad/sim-tap")
    lit_bib_known = {
        "2021NatAs...5.1163S": "Spina2021",
        "2024Natur.627..501L": "Liu2024",
        "2018ApJ...854..138O": "Oh2018",
        "2020ApJ...888L...9N": "Nagar2020",
        "2020MNRAS.492.1164H": "Hawkins2020",
        "2023ApJ...954..151B": "Behmard2023",
        "2004A&A...420..683D": "Desidera2004",
        "2006A&A...454..581D": "Desidera2006",
        "2016ApJ...833L..19T": "Teske2016",
        "2014ApJ...790L..25T": "TucciMaia2014",
        "2018A&A...614A.138A": "Adibekyan2018",
    }
    kw_list = [
        "engulf", "twin", "co-moving", "comoving", "condensation", "refractory",
        "chemical", "abundance", "lithium", "beryllium", "planetary companion",
        "planet-host", "wide binar", "diff. spec", "metallicit",
    ]
    rows = []
    for _, r in candidates_df.iterrows():
        s1, s2 = int(r["source_id1"]), int(r["source_id2"])
        ra1, dec1 = float(r["ra_dr4_1"]), float(r["dec_dr4_1"])
        main_ids, otypes, eng_papers, recent_papers, bib_lit_hits = [], [], [], [], []
        tot_papers = 0
        for sid, ra_q, dec_q in [(s1, ra1, dec1), (s2, float(r.get("ra_dr4_2", ra1)), float(r.get("dec_dr4_2", dec1)))]:
            oid = None
            mid, ot = "", ""
            try:
                q_id = f"""
                SELECT TOP 5 b.oid, b.main_id, b.otype
                FROM ident AS i JOIN basic AS b ON i.oidref = b.oid
                WHERE i.id IN ('Gaia DR3 {sid}', 'Gaia DR2 {sid}')
                  AND b.otype NOT IN ('Pl', 'Pl?')
                """
                res = svc.run_sync(q_id).to_table().to_pandas()
                if len(res) == 0:
                    q_c = f"""
                    SELECT TOP 5 b.oid, b.main_id, b.otype,
                           DISTANCE(POINT('ICRS', {ra_q:.6f}, {dec_q:.6f}), POINT('ICRS', b.ra, b.dec))*3600.0 AS sep_as
                    FROM basic AS b
                    WHERE 1=CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', {ra_q:.6f}, {dec_q:.6f}, {25.0/3600.0:.6f}))
                      AND b.otype NOT IN ('Pl', 'Pl?')
                    ORDER BY sep_as ASC
                    """
                    res = svc.run_sync(q_c).to_table().to_pandas()
                if len(res) > 0:
                    oid = int(res.iloc[0]["oid"])
                    mid = re.sub(r"\s+", " ", str(res.iloc[0]["main_id"]).strip())
                    ot = str(res.iloc[0]["otype"]).strip()
                    qb = f"""
                    SELECT r.bibcode, r.title
                    FROM has_ref AS hr JOIN ref AS r ON hr.oidbibref = r.oidbib
                    WHERE hr.oidref = {oid}
                    """
                    bres = svc.run_sync(qb).to_table().to_pandas()
                    tot_papers += len(bres)
                    bres = bres.sort_values("bibcode", ascending=False)
                    for _, br in bres.iterrows():
                        ttl = str(br["title"])
                        bc = str(br["bibcode"]).strip()
                        recent_papers.append(f"{bc}: {ttl}")
                        for bpref, pname in lit_bib_known.items():
                            if bc.startswith(bpref):
                                bib_lit_hits.append(pname)
                        if any(w in ttl.lower() for w in kw_list):
                            eng_papers.append(f"{bc}: {ttl}")
            except Exception as e:
                mid = f"SIMBAD_ERR:{e}"
            main_ids.append(mid)
            otypes.append(ot)
        rows.append({
            "pair_key": r["pair_key"],
            "instrument": r["instrument"],
            "simbad_main_id1": " / ".join(main_ids),
            "simbad_otype1": " / ".join(otypes),
            "simbad_n_papers1": tot_papers,
            "simbad_lit_hits": ";".join(sorted(set(bib_lit_hits))) if bib_lit_hits else None,
            "simbad_engulf_hits": " || ".join(sorted(set(eng_papers))),
            "simbad_recent_papers": " || ".join(recent_papers[:8]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-doppel", action="store_true")
    parser.add_argument("--refresh-simbad", action="store_true")
    parser.add_argument("--lit-dir", type=str, default=str(LIT_DIR))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    lit_dir = pathlib.Path(args.lit_dir)
    df_res = pd.read_pickle(WORK_DIR / "eso_diff_results.pkl")
    twins = pd.read_pickle(WORK_DIR / "eso_twins_vetted.pkl")
    ctrls = pd.read_pickle(WORK_DIR / "eso_controls.pkl")
    eso = pd.read_pickle(WORK_DIR / "eso_obscore_all.pkl")
    eso_meta = eso.drop_duplicates("dp_id").set_index("dp_id")[["em_min", "em_max", "em_res_power", "snr"]].to_dict("index")

    curated = pd.read_csv(DATA_DIR / "curated_linelist.csv")
    curated = curated[curated["ion"].astype(int).isin(dsp.ATOM_DATA) & (curated["ion"].astype(int) != 19)].reset_index(drop=True)
    fe_ccf = curated[(curated["ion"].isin([26.0, 26.1, 22.0, 22.1, 24.0])) & (curated["wave"].between(3850.0, 8800.0))]
    mask_waves = fe_ccf["wave"].to_numpy()
    mask_weights = np.ones(len(mask_waves))

    df_ok = df_res[df_res["status"] == "ok"].copy().reset_index(drop=True)
    print(f"Successful differential ESO runs: {len(df_ok)} / {len(df_res)} total rows", flush=True)

    # Merge vetted Gaia astrometry + fix <10" close-neighbor check using sep_arcsec > 0.08
    vet_cols = pd.concat([twins, ctrls], ignore_index=True).drop_duplicates(["instrument", "pair_key"])
    merge_cols = [
        c for c in [
            "instrument", "pair_key", "ra_dr4_1", "dec_dr4_1", "ra_dr4_2", "dec_dr4_2",
            "plx_dr4_1", "ruwe_dr4_1", "ruwe_dr4_2", "has_nss_flag", "n_comoving_0p5deg_g19",
        ]
        if c in vet_cols.columns
    ]
    df_ok = df_ok.merge(vet_cols[merge_cols], on=["instrument", "pair_key"], how="left")

    nb_df = pd.read_pickle(WORK_DIR / "gaia_dr4_close_nbrs.pkl")
    true_3rd_nbr = []
    for _, r in df_ok.iterrows():
        sep_p = float(r["pair_sep_as"])
        sub1 = nb_df[(nb_df["dr3_id"] == int(r["source_id1"])) & (nb_df["sep_arcsec"] > 0.08) & ((nb_df["sep_arcsec"] - sep_p).abs() > 0.25)]
        sub2 = nb_df[(nb_df["dr3_id"] == int(r["source_id2"])) & (nb_df["sep_arcsec"] > 0.08) & ((nb_df["sep_arcsec"] - sep_p).abs() > 0.25)]
        b1 = sub1[sub1["nbr_gmag"] < float(r["gmag_1"]) + 4.5]
        b2 = sub2[sub2["nbr_gmag"] < float(r["gmag_2"]) + 4.5]
        true_3rd_nbr.append(int(len(b1) + len(b2)))
    df_ok["n_true_3rd_nbr_10as"] = true_3rd_nbr

    # Spectral quality gate
    df_ok["spec_qc_pass"] = (
        (df_ok["sb2_max"] < 0.18)
        & (df_ok["fwhm_1"] < 20.0)
        & (df_ok["fwhm_2"] < 20.0)
        & (df_ok["fwhm_ratio"] < 1.38)
        & (df_ok["drv_ccf"] < 15.0)
        & (df_ok["n_clean_lines"] >= 40)
        & (df_ok["n_elems"] >= 10)
    )
    df_ok["tier"] = np.where(df_ok["instrument"] == "FEROS", "FEROS", "HIGHRES")

    # Literature Cross-Check across local catalogs & arXiv papers BEFORE calibration
    lit_idx = load_comprehensive_literature_index(lit_dir)
    lit_any_paper, lit_any_label, lit_any_eng = [], [], []
    for r in df_ok.itertuples():
        pk = str(r.pair_key)
        s1, s2 = int(r.source_id1), int(r.source_id2)
        papers = []
        lbl = r.lit_label or ""
        eng = bool(r.lit_engulf) if pd.notna(r.lit_engulf) else False
        if r.lit_paper:
            papers.append(str(r.lit_paper))
        if pk in lit_idx["pair_map"]:
            pm = lit_idx["pair_map"][pk]
            if pm["paper"] not in ";".join(papers):
                papers.append(pm["paper"])
            if not lbl:
                lbl = pm["label"]
            eng = eng or pm["engulf"]
        if np.isfinite(getattr(r, "ra_dr4_1", np.nan)):
            for sn, sra, sdec in lit_idx["sp2_coords"]:
                if abs(sra - r.ra_dr4_1) < 0.02 and abs(sdec - r.dec_dr4_1) < 0.02:
                    if "Spina2021" not in ";".join(papers):
                        papers.append(f"Spina2021({sn})")
                    break
            for wbn, wra, wdec in lit_idx["rows_2603"]:
                if abs(wra - r.ra_dr4_1) < 0.05 and abs(wdec - r.dec_dr4_1) < 0.05:
                    if "arXiv:2603.18603" not in ";".join(papers):
                        papers.append(f"arXiv:2603.18603({wbn})")
                    break
        for tag, gset in lit_idx["arxiv_ids"].items():
            if s1 in gset or s2 in gset:
                if tag not in ";".join(papers):
                    papers.append(f"arXiv:{tag}")
        lit_any_paper.append(";".join(papers) if papers else None)
        lit_any_label.append(lbl if lbl else None)
        lit_any_eng.append(eng)

    df_ok["lit_any_paper"] = lit_any_paper
    df_ok["lit_any_label"] = lit_any_label
    df_ok["lit_any_engulf"] = lit_any_eng

    # Propagate engulfment status & paper labels across identical spectrum pairs (DR2 vs DR3 ID collisions like Liu24_Pair33 == Hawkins20)
    df_ok["dp_sig"] = [
        (r.instrument, tuple(sorted([tuple(sorted(r.spec_opt_dps1)), tuple(sorted(r.spec_opt_dps2))])))
        for r in df_ok.itertuples()
    ]
    sig_eng_map = df_ok.groupby("dp_sig")["lit_any_engulf"].transform(lambda s: bool(s.fillna(False).any()))
    df_ok["lit_any_engulf"] = sig_eng_map

    def _merge_str_list(vals):
        toks = []
        for v in vals:
            if pd.notna(v) and str(v):
                for p in str(v).split(";"):
                    if p and p not in toks:
                        toks.append(p)
        return ";".join(toks) if toks else None

    df_ok["lit_any_paper"] = df_ok.groupby("dp_sig")["lit_any_paper"].transform(_merge_str_list)

    # Query SIMBAD TAP & bibliography for all vetted/anomalous candidates (cached for offline reproduction)
    interesting = df_ok[
        df_ok["pass_twin_astrom"]
        & (~df_ok["is_cluster"])
        & df_ok["spec_qc_pass"]
        & ((df_ok["lit_any_paper"].isna()) | (df_ok["z_tc_12"].abs() >= 2.0))
    ].drop_duplicates("pair_key")
    sim_cache = WORK_DIR / "simbad_novelty_cache.pkl"
    if sim_cache.exists() and not args.refresh_simbad:
        sim_df = pd.read_pickle(sim_cache)
        print(f"\nLoaded cached SIMBAD TAP metadata ({len(sim_df)} pairs)", flush=True)
    else:
        print(f"\nQuerying SIMBAD TAP & bibliography for {len(interesting)} vetted twin pairs...", flush=True)
        sim_df = simbad_novelty_query(interesting)
        sim_df.to_pickle(sim_cache)
    if len(sim_df) > 0:
        df_ok = df_ok.merge(
            sim_df[["pair_key", "simbad_main_id1", "simbad_otype1", "simbad_n_papers1", "simbad_lit_hits", "simbad_engulf_hits", "simbad_recent_papers"]],
            on="pair_key",
            how="left",
        )
        upd_papers = []
        for r in df_ok.itertuples():
            cur_p = str(r.lit_any_paper) if pd.notna(r.lit_any_paper) else ""
            sim_p = str(r.simbad_lit_hits) if pd.notna(getattr(r, "simbad_lit_hits", None)) else ""
            parts = [x for x in cur_p.split(";") if x]
            for sp_t in sim_p.split(";"):
                if sp_t and sp_t not in cur_p:
                    parts.append(sp_t)
            upd_papers.append(";".join(parts) if parts else None)
        df_ok["lit_any_paper"] = upd_papers

    # --- Tier 1: Unrelated Field Doppelgangers (GCE background; TYC 6068 excluded!) ---
    df_dop = build_and_run_doppelgangers(df_ok, eso_meta, curated, mask_waves, mask_weights, n_target=64, workers=args.workers, refresh=args.refresh_doppel)
    bad_dop = df_dop["source_id1"].isin(EXCLUDE_DOPPEL_SIDS) | df_dop["source_id2"].isin(EXCLUDE_DOPPEL_SIDS)
    if bad_dop.any():
        raise RuntimeError(f"TYC 6068 contaminated {int(bad_dop.sum())} doppelganger rows; re-run with --refresh-doppel")
    df_dop["tier"] = np.where(df_dop["instrument"] == "FEROS", "FEROS", "HIGHRES")

    R_dop_all, fl_dop_all, df_dop_noise = compute_empirical_covariance(df_dop, mode="rel_global")
    tier_dop_models = {}
    dop_stats = {}
    dop_loo_map = {}
    null_dop_z_loo = {}
    vif_dop_mad_loo, vif_dop_std_loo, vif_dop_std_in = {}, {}, {}
    for tr in ["HIGHRES", "FEROS"]:
        sub_d = df_dop[df_dop["tier"] == tr].reset_index(drop=True)
        Rt, ft, _ = compute_empirical_covariance(sub_d, mode="rel_global")
        tier_dop_models[tr] = (Rt, ft)
        z_in_d, z_loo_d, st_d = compute_loo_gls_stats(sub_d, mode="rel_global")
        zw_d = sub_d["z_tc_12"].dropna().to_numpy()
        st_d["wls_std_vif"] = float(np.std(zw_d, ddof=1))
        dop_stats[tr] = st_d
        null_dop_z_loo[tr] = z_loo_d
        vif_dop_std_in[tr] = st_d["vif_std_in"]
        vif_dop_std_loo[tr] = st_d["vif_std_loo"]
        vif_dop_mad_loo[tr] = st_d["vif_mad_loo"]
        for i_d, rd in sub_d.iterrows():
            dop_loo_map[(rd["instrument"], rd["pair_key"])] = (z_in_d[i_d], z_loo_d[i_d])
        print(
            f"Doppelganger Null [{tr:7s} N={st_d['n']}]: WLS STD-VIF={st_d['wls_std_vif']:.2f} | "
            f"GLS in-VIF={st_d['vif_std_in']:.2f}, LOO STD-VIF={st_d['vif_std_loo']:.2f}, "
            f"LOO MAD-VIF={st_d['vif_mad_loo']:.2f}, max|z_loo|={st_d['max_abs_loo']:.2f}"
        )

    df_dop["gls_slope"] = [eval_gls_and_chi2(r.elems_dict, *tier_dop_models[r.tier])["gls_slope"] for r in df_dop.itertuples()]
    df_dop["z_gls_raw"] = [dop_loo_map[(r.instrument, r.pair_key)][0] for r in df_dop.itertuples()]
    df_dop["z_gls_loo_raw"] = [dop_loo_map[(r.instrument, r.pair_key)][1] for r in df_dop.itertuples()]

    ok_dop_gls = [eval_gls_and_chi2(r.elems_dict, *tier_dop_models[r.tier]) for r in df_ok.itertuples()]
    df_ok["gls_slope_doppel"] = [x["gls_slope"] for x in ok_dop_gls]
    df_ok["gls_err_doppel"] = [x["gls_err"] for x in ok_dop_gls]
    df_ok["z_gls_doppel_unscaled"] = [x["z_gls"] for x in ok_dop_gls]
    df_ok["z_gls_doppel_mad"] = [r.z_gls_doppel_unscaled / vif_dop_mad_loo[r.tier] for r in df_ok.itertuples()]
    df_ok["z_gls_doppel_insample"] = [r.z_gls_doppel_unscaled / vif_dop_std_in[r.tier] for r in df_ok.itertuples()]
    df_ok["z_gls_doppel"] = [r.z_gls_doppel_unscaled / vif_dop_std_loo[r.tier] for r in df_ok.itertuples()]

    # --- Tier 2: Strictly A Priori Non-Engulfed Unique Literature Binaries (ZERO outcome selection) ---
    conatal_neg_pool = (
        df_ok[df_ok["spec_qc_pass"] & df_ok["lit_any_paper"].notna() & (~df_ok["lit_any_engulf"].fillna(False))]
        .sort_values("pass_twin_astrom", ascending=False)
        .drop_duplicates("dp_sig")
        .copy()
        .reset_index(drop=True)
    )
    print(f"\nA priori Non-Engulfed Unique Literature Calibration Pool: {len(conatal_neg_pool)} rows ({conatal_neg_pool.groupby('tier').size().to_dict()})")

    R_cn_all, fl_cn_all, df_cn_noise = compute_empirical_covariance(conatal_neg_pool, mode="rel_global")
    _, _, df_cn_raw_noise = compute_empirical_covariance(conatal_neg_pool, mode="raw")

    print("\n=== EMPIRICAL CO-NATAL ELEMENT SCATTER (UNSELECTED A PRIORI POOL N =", len(conatal_neg_pool), ") ===")
    merged_noise = df_cn_noise.merge(df_cn_raw_noise[["elem", "mad_dex", "std_dex"]], on="elem", suffixes=("_rel", "_raw"))
    print(merged_noise.to_string(index=False))

    tier_cn_models, tier_raw_models = {}, {}
    cn_stats, rw_stats = {}, {}
    null_cn_z_loo, null_rw_z_loo = {}, {}
    vif_cn_mad_loo, vif_cn_std_loo, vif_cn_std_in = {}, {}, {}
    vif_rw_mad_loo, vif_rw_std_loo, vif_rw_std_in = {}, {}, {}
    pool_dp_loo_rel, pool_dp_loo_raw = {}, {}

    for tr in ["HIGHRES", "FEROS"]:
        sub_cn = conatal_neg_pool[conatal_neg_pool["tier"] == tr].reset_index(drop=True)
        Rc, fc, df_cnt = compute_empirical_covariance(sub_cn, mode="rel_global")
        Rr, fr, df_rwt = compute_empirical_covariance(sub_cn, mode="raw")
        tier_cn_models[tr] = (Rc, fc)
        tier_raw_models[tr] = (Rr, fr)

        zc_in, zc_loo, st_c = compute_loo_gls_stats(sub_cn, mode="rel_global")
        zr_in, zr_loo, st_r = compute_loo_gls_stats(sub_cn, mode="raw")
        zw_c = sub_cn["z_tc_12"].dropna().to_numpy()
        st_c["wls_std_vif"] = float(np.std(zw_c, ddof=1))
        st_c["med_raw_mad_dex"] = float(np.median(df_rwt["mad_dex"]))
        cn_stats[tr] = st_c
        rw_stats[tr] = st_r
        null_cn_z_loo[tr] = zc_loo
        null_rw_z_loo[tr] = zr_loo
        vif_cn_std_in[tr] = st_c["vif_std_in"]
        vif_cn_std_loo[tr] = st_c["vif_std_loo"]
        vif_cn_mad_loo[tr] = st_c["vif_mad_loo"]
        vif_rw_std_in[tr] = st_r["vif_std_in"]
        vif_rw_std_loo[tr] = st_r["vif_std_loo"]
        vif_rw_mad_loo[tr] = st_r["vif_mad_loo"]

        for i_c, rc in sub_cn.iterrows():
            pool_dp_loo_rel[rc["dp_sig"]] = (zc_in[i_c], zc_loo[i_c])
            pool_dp_loo_raw[rc["dp_sig"]] = (zr_in[i_c], zr_loo[i_c])

        print(
            f"Co-Natal Null [{tr:7s} N={st_c['n']}]: WLS STD-VIF={st_c['wls_std_vif']:.2f} | "
            f"GLS rel-MAD={st_c['med_mad_dex']:.4f}, raw-MAD={st_c['med_raw_mad_dex']:.4f} | "
            f"rel in-VIF={st_c['vif_std_in']:.2f}, LOO STD-VIF={st_c['vif_std_loo']:.2f}, LOO MAD-VIF={st_c['vif_mad_loo']:.2f}, max|z_loo|={st_c['max_abs_loo']:.2f} | "
            f"rawcov in-VIF={st_r['vif_std_in']:.2f}, LOO STD-VIF={st_r['vif_std_loo']:.2f}"
        )

    # ESPRESSO-only diagnostics: (1) dispersion of the N ESPRESSO controls under full HIGHRES model, (2) ESPRESSO-only LOO covariance
    esp_cn = conatal_neg_pool[conatal_neg_pool["instrument"] == "ESPRESSO"].reset_index(drop=True)
    Rc_esp, fc_esp, _ = compute_empirical_covariance(esp_cn, mode="rel_global")
    ze_own_in, ze_own_loo, st_esp_own = compute_loo_gls_stats(esp_cn, mode="rel_global")
    ze_in_hr = np.array([pool_dp_loo_rel[r.dp_sig][0] for r in esp_cn.itertuples()])
    ze_loo_hr = np.array([pool_dp_loo_rel[r.dp_sig][1] for r in esp_cn.itertuples()])
    esp_sub_stats = {
        "n_esp": int(len(esp_cn)),
        "esp_under_hr_in_std": float(np.std(ze_in_hr, ddof=1)),
        "esp_under_hr_loo_std": float(np.std(ze_loo_hr, ddof=1)),
        "esp_own_vif_in": st_esp_own["vif_std_in"],
        "esp_own_vif_loo": st_esp_own["vif_std_loo"],
        "esp_own_max_loo": st_esp_own["max_abs_loo"],
    }
    print(
        f"Co-Natal ESPRESSO-only Subset (N={esp_sub_stats['n_esp']}): under HIGHRES model in-std={esp_sub_stats['esp_under_hr_in_std']:.2f}, "
        f"LOO-std={esp_sub_stats['esp_under_hr_loo_std']:.2f} | ESPRESSO-own cov in-VIF={st_esp_own['vif_std_in']:.2f}, LOO STD-VIF={st_esp_own['vif_std_loo']:.2f}"
    )

    conatal_neg_pool["z_gls_cn_rel_raw"] = [pool_dp_loo_rel[r.dp_sig][0] for r in conatal_neg_pool.itertuples()]
    conatal_neg_pool["z_gls_cn_rel_loo_raw"] = [pool_dp_loo_rel[r.dp_sig][1] for r in conatal_neg_pool.itertuples()]
    conatal_neg_pool["z_gls_cn_rawcov_raw"] = [pool_dp_loo_raw[r.dp_sig][0] for r in conatal_neg_pool.itertuples()]
    conatal_neg_pool["z_gls_cn_rawcov_loo_raw"] = [pool_dp_loo_raw[r.dp_sig][1] for r in conatal_neg_pool.itertuples()]

    all_cn_rel = [eval_gls_and_chi2(r.elems_dict, *tier_cn_models[r.tier]) for r in df_ok.itertuples()]
    all_cn_raw = [eval_gls_and_chi2(r.elems_dict, *tier_raw_models[r.tier]) for r in df_ok.itertuples()]
    df_ok["gls_slope_conatal"] = [x["gls_slope"] for x in all_cn_rel]
    df_ok["gls_err_conatal"] = [x["gls_err"] for x in all_cn_rel]
    df_ok["z_gls_conatal_unscaled"] = [x["z_gls"] for x in all_cn_rel]
    df_ok["gls_slope_rawcov"] = [x["gls_slope"] for x in all_cn_raw]
    df_ok["gls_err_rawcov"] = [x["gls_err"] for x in all_cn_raw]
    df_ok["z_gls_rawcov_unscaled"] = [x["z_gls"] for x in all_cn_raw]

    # Strictly out-of-sample LOO z-scores: pool members (identified by dp_sig) use their LOO z_raw!
    df_ok["in_conatal_pool"] = df_ok["dp_sig"].isin(pool_dp_loo_rel)
    z_cn_raw_oos = [
        pool_dp_loo_rel[r.dp_sig][1] if r.dp_sig in pool_dp_loo_rel else r.z_gls_conatal_unscaled
        for r in df_ok.itertuples()
    ]
    z_rw_raw_oos = [
        pool_dp_loo_raw[r.dp_sig][1] if r.dp_sig in pool_dp_loo_raw else r.z_gls_rawcov_unscaled
        for r in df_ok.itertuples()
    ]
    df_ok["z_gls_conatal_insample"] = [r.z_gls_conatal_unscaled / vif_cn_std_in[r.tier] for r in df_ok.itertuples()]
    df_ok["z_gls_conatal_mad"] = [z_raw / vif_cn_mad_loo[r.tier] for z_raw, r in zip(z_cn_raw_oos, df_ok.itertuples())]
    df_ok["z_gls_conatal"] = [z_raw / vif_cn_std_loo[r.tier] for z_raw, r in zip(z_cn_raw_oos, df_ok.itertuples())]
    df_ok["z_gls_rawcov"] = [z_raw / vif_rw_std_loo[r.tier] for z_raw, r in zip(z_rw_raw_oos, df_ok.itertuples())]
    df_ok["z_gls_cal"] = df_ok["z_gls_conatal"]

    # Empirical rank exceedance counts against out-of-sample LOO nulls (strictly excluding self if in pool)
    emp_cn_gt, emp_cn_tot, emp_cn_p = [], [], []
    emp_dp_gt, emp_dp_tot, emp_dp_p = [], [], []
    for r in df_ok.itertuples():
        sub_cn_t = conatal_neg_pool[conatal_neg_pool["tier"] == r.tier]
        mask_cn = (sub_cn_t["dp_sig"] != r.dp_sig).to_numpy()
        ncn = np.abs(sub_cn_t.loc[mask_cn, "z_gls_cn_rel_loo_raw"].to_numpy() / vif_cn_std_loo[r.tier])
        k_cn = int(np.sum(ncn >= abs(r.z_gls_conatal)))
        emp_cn_gt.append(k_cn)
        emp_cn_tot.append(len(ncn))
        emp_cn_p.append((k_cn + 1.0) / (len(ncn) + 1.0))

        sub_dp_t = df_dop[df_dop["tier"] == r.tier]
        mask_dp = (sub_dp_t["pair_key"] != r.pair_key).to_numpy()
        ndp = np.abs(sub_dp_t.loc[mask_dp, "z_gls_loo_raw"].to_numpy() / vif_dop_std_loo[r.tier])
        k_dp = int(np.sum(ndp >= abs(r.z_gls_doppel)))
        emp_dp_gt.append(k_dp)
        emp_dp_tot.append(len(ndp))
        emp_dp_p.append((k_dp + 1.0) / (len(ndp) + 1.0))

    df_ok["n_conatal_null_exceed"] = emp_cn_gt
    df_ok["n_conatal_null_total"] = emp_cn_tot
    df_ok["p_emp_conatal_bound"] = emp_cn_p
    df_ok["n_doppel_null_exceed"] = emp_dp_gt
    df_ok["n_doppel_null_total"] = emp_dp_tot
    df_ok["p_emp_doppel_bound"] = emp_dp_p

    # Candidate twins multiplicity accounting
    vetted_twins = df_ok[df_ok["pass_twin_astrom"] & (~df_ok["is_cluster"]) & df_ok["spec_qc_pass"]].copy()
    n_cand_rows = len(vetted_twins)
    n_cand_sys = vetted_twins["pair_key"].nunique()
    n_novel_sys = vetted_twins[vetted_twins["lit_any_paper"].isna()]["pair_key"].nunique()
    print(f"\nClean spectroscopically-vetted Gaia DR4 twin systems: {n_cand_rows} instrument-pair rows ({n_cand_sys} unique systems, {n_novel_sys} novel)")

    df_ok["p_norm_2s_conatal"] = 2.0 * stats.norm.sf(np.abs(df_ok["z_gls_conatal"]))
    df_ok["p_norm_2s_doppel"] = 2.0 * stats.norm.sf(np.abs(df_ok["z_gls_doppel"]))
    df_ok["p_sidak_rows_norm"] = 1.0 - np.power(np.clip(1.0 - df_ok["p_norm_2s_conatal"], 0.0, 1.0), max(n_cand_rows, 1))
    df_ok["p_sidak_sys_norm"] = 1.0 - np.power(np.clip(1.0 - df_ok["p_norm_2s_conatal"], 0.0, 1.0), max(n_cand_sys, 1))

    rich_sign = np.where(df_ok["rich_star"] == 1, 1.0, -1.0)
    df_ok["da_li_rich_minus_poor"] = df_ok["da_li_12"] * rich_sign
    df_ok["da_be_rich_minus_poor"] = df_ok["da_be_12"] * rich_sign

    # Dataset provenance counts for dynamic reporting (zero hardcoded prose!)
    eb21_cache = pd.read_pickle(WORK_DIR / "eb21_rlt001_clean.pkl")
    lit_res = pd.read_pickle(WORK_DIR / "literature_pairs_resolved.pkl")
    hd90_rows = df_ok[df_ok["pair_key"] == "3890860179670959104_3890860183966486656"]
    hd90_info = {
        "n_rows": int(len(hd90_rows)),
        "z_cn_loo": float(hd90_rows.iloc[0]["z_gls_conatal"]) if len(hd90_rows) else None,
        "z_cn_in": float(hd90_rows.iloc[0]["z_gls_conatal_insample"]) if len(hd90_rows) else None,
        "z_cn_loo_raw": float(pool_dp_loo_rel[hd90_rows.iloc[0]["dp_sig"]][1]) if (len(hd90_rows) and hd90_rows.iloc[0]["dp_sig"] in pool_dp_loo_rel) else None,
    }

    cal_summary = {
        "n_eso_spectra": int(len(eso)),
        "n_eb21_clean": int(len(eb21_cache)),
        "n_lit_resolved": int(len(lit_res)),
        "n_lit_total": int(len(pd.read_csv(LIT_DIR / "known_pairs.csv"))),
        "n_conatal_total": int(len(conatal_neg_pool)),
        "n_conatal_raw_qc_rows": int(len(df_ok[df_ok["spec_qc_pass"] & df_ok["lit_any_paper"].notna() & (~df_ok["lit_any_engulf"].fillna(False))])),
        "n_dop_total": int(len(df_dop)),
        "cn_stats": cn_stats,
        "rw_stats": rw_stats,
        "dop_stats": dop_stats,
        "esp_subset": esp_sub_stats,
        "n_cand_rows": int(n_cand_rows),
        "n_cand_sys": int(n_cand_sys),
        "n_novel_sys": int(n_novel_sys),
        "z_sidak_rows": float(stats.norm.isf(0.01 / (2.0 * max(n_cand_rows, 1)))),
        "z_sidak_sys": float(stats.norm.isf(0.01 / (2.0 * max(n_cand_sys, 1)))),
        "hd90483_dual": hd90_info,
    }
    (WORK_DIR / "calibration_summary.json").write_text(json.dumps(cal_summary, indent=2))

    # Save models so 06 scores 3-epoch coadds & ESPRESSO-only LOO identically
    cal_meta = {
        "tier_cn_models": tier_cn_models,
        "tier_raw_models": tier_raw_models,
        "tier_dop_models": tier_dop_models,
        "esp_own_model": (Rc_esp, fc_esp),
        "vif_cn_mad": vif_cn_mad_loo,
        "vif_cn_std": vif_cn_std_loo,
        "vif_cn_std_in": vif_cn_std_in,
        "vif_rw_std": vif_rw_std_loo,
        "vif_rw_std_in": vif_rw_std_in,
        "vif_dop_mad": vif_dop_mad_loo,
        "vif_dop_std": vif_dop_std_loo,
        "vif_dop_std_in": vif_dop_std_in,
        "esp_subset": esp_sub_stats,
        "n_cand_rows": n_cand_rows,
        "n_cand_sys": n_cand_sys,
    }
    pd.to_pickle(cal_meta, WORK_DIR / "calibration_models.pkl")
    df_ok.to_pickle(WORK_DIR / "eso_calibrated_all.pkl")
    df_dop.to_pickle(WORK_DIR / "eso_doppelganger_calibrated.pkl")
    conatal_neg_pool.to_pickle(WORK_DIR / "eso_conatal_calibrated.pkl")
    df_dop_noise.to_csv(WORK_DIR / "empirical_elem_noise.csv", index=False)
    merged_noise.to_csv(WORK_DIR / "conatal_elem_noise.csv", index=False)
    np.save(WORK_DIR / "empirical_corr_matrix.npy", R_dop_all)
    np.save(WORK_DIR / "conatal_corr_matrix.npy", R_cn_all)

    cols_show = [
        "instrument", "target1", "target2", "lit_any_paper", "lit_any_label", "spec_qc_pass",
        "fe1_line_std", "fe1_dx_12", "ref_minus_vol_12", "tc_slope_12",
        "z_gls_conatal", "z_gls_rawcov", "z_gls_doppel", "p_emp_conatal_bound", "da_li_rich_minus_poor",
    ]
    print("\n=== TOP SURVIVING VETTED TWINS (SORTED BY |z_gls_conatal| [LOO STD-VIF]) ===")
    top_tw = df_ok[df_ok["pass_twin_astrom"] & (~df_ok["is_cluster"])].sort_values("z_gls_conatal", key=np.abs, ascending=False)
    print(top_tw[cols_show].head(25).to_string(index=False))

    print("\n=== ALL KNOWN LITERATURE POSITIVE & NEGATIVE CONTROLS (SORTED BY |z_gls_conatal|) ===")
    ct_sub = df_ok[df_ok["lit_any_paper"].notna()].sort_values("z_gls_conatal", key=np.abs, ascending=False)
    print(ct_sub[["instrument", "lit_any_label", "lit_any_engulf", "spec_qc_pass", "fe1_line_std", "fe1_dx_12", "ref_minus_vol_12", "z_gls_conatal", "z_gls_rawcov", "z_gls_doppel", "da_li_rich_minus_poor", "da_be_rich_minus_poor"]].head(40).to_string(index=False))


if __name__ == "__main__":
    main()
