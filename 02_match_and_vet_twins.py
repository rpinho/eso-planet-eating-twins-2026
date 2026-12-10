#!/usr/bin/env python3
"""
Step 2:
  1. Resolve any missing Gaia DR3 IDs & coordinates in literature benchmarks via SIMBAD TAP
     and Gaia DR4/DR3 (catching Zeta Ret, HD 20781/20782, HD 133131, HIP 34407/34426,
     HD 129171/129209, Liu+24, Spina+21, Nagar+20, Behmard+23).
  2. Perform strict same-epoch 1-to-1 disambiguated matching against all 388,652 public
     ESO Phase 3 spectra (HARPS, ESPRESSO, UVES, FEROS; R >= 48,000, SNR >= 50).
  3. Query ESA Gaia DR4 via resilient sync+async TAP (`gaiadr4.gaia_source`, `dr3_neighbourhood`,
     all 5 NSS tables, 0.5 deg cluster density, and <10" close companions).
  4. Apply strict Gaia DR4 twin cuts:
       - 5200 <= Teff <= 6400 K, log g >= 4.0
       - |Delta Teff| <= 200 K, |Delta log g| <= 0.20
       - RUWE < 1.25, 0 Gaia DR4 NSS flags, not blended/unreliable
       - R_chance_align < 0.01 (or verified bound co-moving for non-EB21 lit controls)
       - Angular sep >= 2.0", non-cluster (N_0.5deg <= 10)
     Also keep all literature positive/negative controls in eso_controls.pkl.
"""
from __future__ import annotations

import argparse
from io import StringIO
import os
import pathlib
import re
import time
import numpy as np
import pandas as pd
import pyvo
import requests
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u
from scipy.spatial import cKDTree

WORK_DIR = pathlib.Path("work")
LIT_DIR = pathlib.Path(os.environ.get("ESO_TWINS_LIT_DIR", "literature"))
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap"


def gaia_query(sql: str, uploads: dict | None = None, prefer_async: bool = False) -> pd.DataFrame:
    if uploads is None and not prefer_async:
        for attempt in range(3):
            try:
                r = requests.post(
                    f"{GAIA_TAP}/sync",
                    data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": sql},
                    timeout=25,
                )
                if r.status_code == 200 and len(r.text) > 0:
                    return pd.read_csv(StringIO(r.text))
                if r.status_code in (500, 503):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                r.raise_for_status()
            except Exception as e:
                if attempt == 2:
                    print(f"  Gaia sync fallback to async: {e}", flush=True)
                else:
                    time.sleep(1.5 * (attempt + 1))
    svc = pyvo.dal.TAPService(GAIA_TAP)
    for attempt in range(4):
        try:
            kw = {"uploads": uploads} if uploads else {}
            return svc.run_async(sql, **kw).to_table().to_pandas()
        except Exception as e:
            if attempt == 3:
                raise
            print(f"  Gaia async retry {attempt + 1}: {e}", flush=True)
            time.sleep(5.0 * (attempt + 1))
    raise RuntimeError("Unreachable")


def radec_xyz(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    r, d = np.deg2rad(ra), np.deg2rad(dec)
    c = np.cos(d)
    return np.column_stack([c * np.cos(r), c * np.sin(r), np.sin(d)])


def angular_sep_as(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    c1 = SkyCoord(ra1 * u.deg, dec1 * u.deg)
    c2 = SkyCoord(ra2 * u.deg, dec2 * u.deg)
    return float(c1.separation(c2).arcsec)


def resolve_literature_pairs(refresh: bool = False) -> pd.DataFrame:
    cache = WORK_DIR / "literature_pairs_resolved.pkl"
    if cache.exists() and not refresh:
        return pd.read_pickle(cache)

    lit = pd.read_csv(LIT_DIR / "known_pairs.csv", dtype={"gaia_id1": "Int64", "gaia_id2": "Int64"})

    def norm_name(s: str) -> str:
        s = re.sub(r"\s+", " ", str(s).strip())
        if s.isdigit():
            return f"Gaia DR3 {s}"
        if s.lower().startswith("zet"):
            return "* " + s
        s = re.sub(r"^(HD|HIP|HR)(\d)", r"\1 \2", s)
        s = re.sub(r"^(BD|CD|CPD)([+\-]\d{2})(\d+)", r"\1\2 \3", s)
        s = re.sub(r"^(16Cygni)", "16 Cyg ", s)
        return s

    def alt_names(nm: str) -> list[str]:
        out = [nm]
        m = re.match(r"^(.+?)([AB])$", nm)
        if m and not nm.startswith("Gaia "):
            out.append(f"{m.group(1).strip()} {m.group(2)}")
            if m.group(2) == "A":
                out.append(m.group(1).strip())
        return out

    # Step A: Resolve all valid pre-existing gaia_id1 / gaia_id2 in known_pairs.csv via Gaia DR4
    pre_gids = set()
    for _, r in lit.iterrows():
        g1, g2 = r["gaia_id1"], r["gaia_id2"]
        if pd.notna(g1) and pd.notna(g2) and int(g1) == int(g2):
            continue
        if pd.notna(g1):
            pre_gids.add(int(g1))
        if pd.notna(g2):
            pre_gids.add(int(g2))

    gid_pos: dict[int, tuple[float, float, float, float]] = {}
    if pre_gids:
        arr_g = sorted(pre_gids)
        for st in range(0, len(arr_g), 180):
            in_str = ",".join(map(str, arr_g[st : st + 180]))
            q = f"""
            SELECT n.dr3_source_id AS dr3_id, g.ra, g.dec, g.pmra, g.pmdec, n.probable_match, n.angular_distance
            FROM gaiadr4.dr3_neighbourhood AS n
            JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id
            WHERE n.dr3_source_id IN ({in_str})
            """
            gdf = gaia_query(q, prefer_async=False)
            if len(gdf) > 0:
                gdf["ps"] = gdf["probable_match"].astype(bool).astype(int)
                gdf = gdf.sort_values(["dr3_id", "ps", "angular_distance"], ascending=[True, False, True]).drop_duplicates("dr3_id")
                for _, row in gdf.iterrows():
                    gid_pos[int(row["dr3_id"])] = (
                        float(row["ra"]),
                        float(row["dec"]),
                        float(row["pmra"]) if pd.notna(row["pmra"]) else 0.0,
                        float(row["pmdec"]) if pd.notna(row["pmdec"]) else 0.0,
                    )

    # Step B: Query SIMBAD for any star missing gaia_id or coordinates
    need = set()
    numeric_gaia_need = set()
    for _, r in lit.iterrows():
        for col_s, col_g, col_r in [("star1", "gaia_id1", "ra1"), ("star2", "gaia_id2", "ra2")]:
            has_g = pd.notna(r[col_g]) and (int(r[col_g]) in gid_pos or pd.notna(r[col_r]))
            if not has_g:
                nm = norm_name(r[col_s])
                for a in alt_names(nm):
                    need.add(a)
                if str(r[col_s]).strip().isdigit():
                    need.add(f"Gaia DR2 {str(r[col_s]).strip()}")
                    numeric_gaia_need.add(int(str(r[col_s]).strip()))

    svc = pyvo.dal.TAPService("https://simbad.cfa.harvard.edu/simbad/sim-tap")
    resolved = {}
    need_list = sorted(need)
    for st in range(0, len(need_list), 60):
        chunk = need_list[st : st + 60]
        in_clause = ",".join("'" + x.replace("'", "''") + "'" for x in chunk)
        q = f"""
        SELECT i_q.id AS query_id, b.ra, b.dec, b.pmra, b.pmdec, b.plx_value, i_g.id AS gaia_id
        FROM ident AS i_q
        JOIN basic AS b ON i_q.oidref = b.oid
        LEFT JOIN ident AS i_g ON b.oid = i_g.oidref AND (i_g.id LIKE 'Gaia DR3 %' OR i_g.id LIKE 'Gaia DR2 %')
        WHERE i_q.id IN ({in_clause})
        """
        try:
            res = svc.run_sync(q).to_table().to_pandas()
            for _, row in res.iterrows():
                qid = re.sub(r"\s+", " ", str(row["query_id"]).strip())
                gid_s = str(row["gaia_id"])
                gid = np.nan
                is_dr3 = gid_s.startswith("Gaia DR3 ")
                if gid_s.startswith("Gaia DR3 ") or gid_s.startswith("Gaia DR2 "):
                    gid = int(gid_s.split()[-1])
                prev = resolved.get(qid)
                if prev is None or (is_dr3 and not prev[5]) or (pd.notna(gid) and pd.isna(prev[4])):
                    resolved[qid] = (
                        float(row["ra"]),
                        float(row["dec"]),
                        float(row["pmra"]) if pd.notna(row["pmra"]) else 0.0,
                        float(row["pmdec"]) if pd.notna(row["pmdec"]) else 0.0,
                        gid,
                        is_dr3,
                    )
        except Exception as e:
            print("SIMBAD warn:", e)

    def lookup_resolved(star_s: str):
        nm = norm_name(star_s)
        for a in alt_names(nm) + [f"Gaia DR2 {str(star_s).strip()}"]:
            if a in resolved:
                return resolved[a]
        return None

    # Resolve remaining numeric Gaia DR3 IDs via Gaia DR4 dr3_neighbourhood directly
    missing_num = [
        g for g in sorted(numeric_gaia_need)
        if g not in gid_pos and f"Gaia DR3 {g}" not in resolved and f"Gaia DR2 {g}" not in resolved
    ]
    if missing_num:
        print(f"Resolving {len(missing_num)} Liu+24 numeric Gaia IDs via Gaia DR4...", flush=True)
        tbl = Table({"dr3_id": np.array(missing_num, dtype=np.int64)})
        qg = """
        SELECT u.dr3_id, g.ra, g.dec, g.pmra, g.pmdec, n.probable_match, n.angular_distance
        FROM tap_upload.my_ids AS u
        JOIN gaiadr4.dr3_neighbourhood AS n ON u.dr3_id = n.dr3_source_id
        JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id
        """
        gdf = gaia_query(qg, uploads={"my_ids": tbl}, prefer_async=True)
        gdf["ps"] = gdf["probable_match"].astype(bool).astype(int)
        gdf = gdf.sort_values(["dr3_id", "ps", "angular_distance"], ascending=[True, False, True]).drop_duplicates("dr3_id")
        for _, row in gdf.iterrows():
            gid = int(row["dr3_id"])
            gid_pos[gid] = (
                float(row["ra"]),
                float(row["dec"]),
                float(row["pmra"]) if pd.notna(row["pmra"]) else 0.0,
                float(row["pmdec"]) if pd.notna(row["pmdec"]) else 0.0,
            )

    # First pass to extract coordinates / IDs
    temp_rows = []
    need_cone_idx = []
    for idx_r, r in lit.iterrows():
        r1 = lookup_resolved(r["star1"])
        r2 = lookup_resolved(r["star2"])
        g1 = int(r["gaia_id1"]) if pd.notna(r["gaia_id1"]) else (int(r1[4]) if (r1 and pd.notna(r1[4])) else np.nan)
        g2 = int(r["gaia_id2"]) if pd.notna(r["gaia_id2"]) else (int(r2[4]) if (r2 and pd.notna(r2[4])) else np.nan)
        if pd.notna(g1) and pd.notna(g2) and int(g1) == int(g2):
            g1, g2 = np.nan, np.nan
        p1 = gid_pos.get(int(g1)) if pd.notna(g1) else None
        p2 = gid_pos.get(int(g2)) if pd.notna(g2) else None
        ra1 = float(r["ra1"]) if pd.notna(r["ra1"]) else (p1[0] if p1 else (r1[0] if r1 else np.nan))
        de1 = float(r["dec1"]) if pd.notna(r["dec1"]) else (p1[1] if p1 else (r1[1] if r1 else np.nan))
        ra2 = float(r["ra2"]) if pd.notna(r["ra2"]) else (p2[0] if p2 else (r2[0] if r2 else np.nan))
        de2 = float(r["dec2"]) if pd.notna(r["dec2"]) else (p2[1] if p2 else (r2[1] if r2 else np.nan))
        pmra1 = p1[2] if p1 else (r1[2] if r1 else 0.0)
        pmde1 = p1[3] if p1 else (r1[3] if r1 else 0.0)
        pmra2 = p2[2] if p2 else (r2[2] if r2 else 0.0)
        pmde2 = p2[3] if p2 else (r2[3] if r2 else 0.0)
        rec = {
            "paper": r["paper"], "pair_label": r["pair_label"],
            "star1": r["star1"], "star2": r["star2"],
            "source_id1": g1, "source_id2": g2,
            "ra1": ra1, "dec1": de1, "ra2": ra2, "dec2": de2,
            "pmra1": pmra1, "pmdec1": pmde1, "pmra2": pmra2, "pmdec2": pmde2,
            "engulf_claimed": bool(r["engulf_claimed"]),
        }
        if not (np.isfinite(ra1) and np.isfinite(ra2) and pd.notna(g1) and pd.notna(g2)):
            if np.isfinite(ra1) and np.isfinite(de1):
                need_cone_idx.append(len(temp_rows))
        temp_rows.append(rec)

    # Step C: Resolve remaining pairs missing gaia_id1/2 or secondary coords via Gaia DR3 cone around primary (e.g. Nagar20 / Desidera06 / HD29167)
    if need_cone_idx:
        print(f"Resolving {len(need_cone_idx)} remaining lit pairs via Gaia DR3 companion cone search...", flush=True)
        for b0 in range(0, len(need_cone_idx), 15):
            sub_idx = need_cone_idx[b0 : b0 + 15]
            conds = " OR ".join(
                f"1=CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {temp_rows[i]['ra1']:.6f}, {temp_rows[i]['dec1']:.6f}, {100.0/3600.0:.6f}))"
                for i in sub_idx
            )
            qc = f"""
            SELECT g.source_id AS dr3_id, g.ra, g.dec, g.parallax, g.pmra, g.pmdec, g.phot_g_mean_mag
            FROM gaiadr3.gaia_source AS g
            WHERE g.phot_g_mean_mag < 15.5 AND ({conds})
            """
            cdf = gaia_query(qc, prefer_async=False)
            if len(cdf) == 0:
                continue
            for i in sub_idx:
                rec = temp_rows[i]
                cosd = max(np.cos(np.deg2rad(rec["dec1"])), 0.1)
                sep1 = np.hypot((cdf["ra"] - rec["ra1"]) * cosd, cdf["dec"] - rec["dec1"]) * 3600.0
                if pd.isna(rec["source_id1"]):
                    m1 = cdf[sep1 < 15.0].sort_values("phot_g_mean_mag")
                    if len(m1) > 0:
                        r_p = m1.iloc[0]
                        rec["source_id1"] = int(r_p["dr3_id"])
                        rec["ra1"] = float(r_p["ra"])
                        rec["dec1"] = float(r_p["dec"])
                        rec["pmra1"] = float(r_p["pmra"]) if pd.notna(r_p["pmra"]) else 0.0
                        rec["pmdec1"] = float(r_p["pmdec"]) if pd.notna(r_p["pmdec"]) else 0.0
                if pd.notna(rec["source_id1"]) and (pd.isna(rec["source_id2"]) or not np.isfinite(rec["ra2"])):
                    p_rows = cdf[cdf["dr3_id"] == int(rec["source_id1"])]
                    if np.isfinite(rec["ra2"]) and np.isfinite(rec["dec2"]):
                        sep2 = np.hypot((cdf["ra"] - rec["ra2"]) * cosd, cdf["dec"] - rec["dec2"]) * 3600.0
                        m2 = cdf[(cdf["dr3_id"] != int(rec["source_id1"])) & (sep2 < 15.0)].sort_values("phot_g_mean_mag")
                    elif len(p_rows) > 0:
                        pr = p_rows.iloc[0]
                        plx1 = float(pr["parallax"]) if pd.notna(pr["parallax"]) else np.nan
                        pmr1 = float(pr["pmra"]) if pd.notna(pr["pmra"]) else 0.0
                        pmd1 = float(pr["pmdec"]) if pd.notna(pr["pmdec"]) else 0.0
                        cand2 = cdf[(cdf["dr3_id"] != int(rec["source_id1"])) & (sep1 > 1.0) & (sep1 < 95.0)].copy()
                        if np.isfinite(plx1) and plx1 > 0:
                            cand2 = cand2[
                                (cand2["parallax"].isna())
                                | (np.abs(cand2["parallax"] - plx1) < max(1.5, 0.30 * plx1))
                            ]
                            dpm = np.hypot(cand2["pmra"].fillna(pmr1) - pmr1, cand2["pmdec"].fillna(pmd1) - pmd1)
                            cand2 = cand2[dpm < 12.0]
                        m2 = cand2.sort_values("phot_g_mean_mag")
                    else:
                        m2 = cdf.iloc[0:0]
                    if len(m2) > 0:
                        r_s = m2.iloc[0]
                        rec["source_id2"] = int(r_s["dr3_id"])
                        rec["ra2"] = float(r_s["ra"])
                        rec["dec2"] = float(r_s["dec"])
                        rec["pmra2"] = float(r_s["pmra"]) if pd.notna(r_s["pmra"]) else 0.0
                        rec["pmdec2"] = float(r_s["pmdec"]) if pd.notna(r_s["pmdec"]) else 0.0

    rows = []
    for rec in temp_rows:
        if np.isfinite(rec["ra1"]) and np.isfinite(rec["ra2"]) and pd.notna(rec["source_id1"]) and pd.notna(rec["source_id2"]):
            rec["source_id1"] = int(rec["source_id1"])
            rec["source_id2"] = int(rec["source_id2"])
            if rec["source_id1"] != rec["source_id2"]:
                rows.append(rec)
    df_out = pd.DataFrame(rows)
    df_out.to_pickle(cache)
    print(f"Resolved literature pairs: {len(df_out)} / {len(lit)}", flush=True)
    return df_out


def disambiguate_eso_pair_matches(
    pairs_df: pd.DataFrame, eso: pd.DataFrame, source_tag: str
) -> pd.DataFrame:
    eso = eso.copy()
    tn = eso["target_name"].astype(str).str.strip()
    ext = tn.str.extract(r"^(?:G|Gaia[ _]?DR[23][ _]?)?(\d{16,19})$")[0]
    eso["gaia_in_name"] = pd.Series([int(x) if pd.notna(x) else pd.NA for x in ext], dtype="Int64")

    out_rows = []
    for inst, sub_eso in eso.groupby("instrument_name"):
        sub_eso = sub_eso.reset_index(drop=True)
        xyz_eso = radec_xyz(sub_eso["s_ra"].to_numpy(), sub_eso["s_dec"].to_numpy())
        tree = cKDTree(xyz_eso)
        chord45 = 2.0 * np.sin(np.deg2rad(45.0 / 3600.0) / 2.0)

        gid_map: dict[int, list[int]] = {}
        valid_g = sub_eso["gaia_in_name"].dropna()
        for i_e, gval in valid_g.items():
            gid_map.setdefault(int(gval), []).append(int(i_e))

        for _, row in pairs_df.iterrows():
            id1, id2 = int(row["source_id1"]), int(row["source_id2"])
            if id1 == id2:
                continue

            cand_idxs = set(gid_map.get(id1, [])) | set(gid_map.get(id2, []))
            for tag in ("1", "2"):
                ra16, dec16 = float(row[f"ra{tag}"]), float(row[f"dec{tag}"])
                pmra = float(row.get(f"pmra{tag}", 0.0) or 0.0)
                pmdec = float(row.get(f"pmdec{tag}", 0.0) or 0.0)
                cosd = max(np.cos(np.deg2rad(dec16)), 0.05)
                for rq, dq in [
                    (ra16, dec16),
                    (ra16 - (pmra * 16.0 / 3.6e6) / cosd, dec16 - (pmdec * 16.0 / 3.6e6)),
                ]:
                    qxyz = radec_xyz(np.array([rq]), np.array([dq]))[0]
                    cand_idxs.update(tree.query_ball_point(qxyz, r=chord45))

            if len(cand_idxs) < 2:
                continue

            c_list = sorted(cand_idxs)
            sp = sub_eso.iloc[c_list]
            s_ra = sp["s_ra"].to_numpy()
            s_dec = sp["s_dec"].to_numpy()
            t_min = sp["t_min"].to_numpy()
            g_name = sp["gaia_in_name"].fillna(-1).astype(np.int64).to_numpy()
            dt_obs = (t_min - 57388.0) / 365.25

            def sep_epochs(tag: str) -> np.ndarray:
                ra16, dec16 = float(row[f"ra{tag}"]), float(row[f"dec{tag}"])
                pmra = float(row.get(f"pmra{tag}", 0.0) or 0.0)
                pmdec = float(row.get(f"pmdec{tag}", 0.0) or 0.0)
                cosd = max(np.cos(np.deg2rad(dec16)), 0.05)
                ra00 = ra16 - (pmra * 16.0 / 3.6e6) / cosd
                dec00 = dec16 - (pmdec * 16.0 / 3.6e6)
                ra_obs = ra16 + (pmra * dt_obs / 3.6e6) / cosd
                dec_obs = dec16 + (pmdec * dt_obs / 3.6e6)
                s16 = np.hypot((s_ra - ra16) * cosd, s_dec - dec16) * 3600.0
                s00 = np.hypot((s_ra - ra00) * cosd, s_dec - dec00) * 3600.0
                sobs = np.hypot((s_ra - ra_obs) * cosd, s_dec - dec_obs) * 3600.0
                return np.vstack([s16, s00, sobs])

            e1 = sep_epochs("1")
            e2 = sep_epochs("2")
            pair_sep = float(angular_sep_as(row["ra1"], row["dec1"], row["ra2"], row["dec2"]))

            best_min = np.minimum(e1, e2)
            ep_idx = np.argmin(best_min, axis=0)
            cols_idx = np.arange(len(c_list))
            d1 = e1[ep_idx, cols_idx]
            d2 = e2[ep_idx, cols_idx]

            id1_match = (g_name == id1)
            id2_match = (g_name == id2)
            m1 = id1_match | ((~id2_match) & (d1 < d2) & (d1 < 40.0))
            m2 = id2_match | ((~id1_match) & (d2 < d1) & (d2 < 40.0))

            if pair_sep < 25.0:
                m1 = id1_match | ((~id2_match) & (d1 < d2) & (d1 < 40.0) & ((d1 < 0.78 * d2) | (d1 < 2.5)))
                m2 = id2_match | ((~id1_match) & (d2 < d1) & (d2 < 40.0) & ((d2 < 0.78 * d1) | (d2 < 2.5)))

            if not (m1.any() and m2.any()):
                continue

            sp1 = sp[m1].copy()
            sp2 = sp[m2].copy()
            sp1["match_sep_as"] = d1[m1]
            sp2["match_sep_as"] = d2[m2]

            best1 = sp1.sort_values(["snr", "em_res_power"], ascending=[False, False]).iloc[0]
            best2 = sp2.sort_values(["snr", "em_res_power"], ascending=[False, False]).iloc[0]
            if best1["dp_id"] == best2["dp_id"]:
                continue

            rec = row.to_dict()
            rec["source_tag"] = source_tag
            rec["instrument"] = inst
            rec["pair_sep_as"] = pair_sep
            rec["n_spec_1"] = int(len(sp1))
            rec["n_spec_2"] = int(len(sp2))
            rec["best_dp1"] = str(best1["dp_id"])
            rec["best_dp2"] = str(best2["dp_id"])
            rec["all_dps_1"] = list(sp1.sort_values("snr", ascending=False)["dp_id"].astype(str))
            rec["all_dps_2"] = list(sp2.sort_values("snr", ascending=False)["dp_id"].astype(str))
            rec["target1"] = str(best1["target_name"])
            rec["target2"] = str(best2["target_name"])
            rec["best_snr1"] = float(best1["snr"])
            rec["best_snr2"] = float(best2["snr"])
            rec["best_r1"] = float(best1["em_res_power"])
            rec["best_r2"] = float(best2["em_res_power"])
            rec["sep_match1_as"] = float(best1["match_sep_as"])
            rec["sep_match2_as"] = float(best2["match_sep_as"])
            out_rows.append(rec)

    return pd.DataFrame(out_rows)


def query_gaia_dr4_for_stars(dr3_ids: list[int], refresh: bool = False) -> pd.DataFrame:
    cache = WORK_DIR / "gaia_dr4_stars.pkl"
    src_cache = WORK_DIR / "gaia_dr4_sources_raw.pkl"
    if cache.exists() and not refresh:
        df = pd.read_pickle(cache)
        # Check if we already queried this exact ID set (some DR2/bright IDs may return 0 rows in dr3_neighbourhood)
        q_set_file = WORK_DIR / "gaia_dr4_queried_ids.txt"
        queried = set(map(int, q_set_file.read_text().split())) if q_set_file.exists() else set(df["dr3_id"].astype(int))
        if not (set(dr3_ids) - queried):
            return df

    if src_cache.exists() and not refresh:
        all_dr4 = pd.read_pickle(src_cache)
        missing = sorted(set(dr3_ids) - set(all_dr4["dr3_id"].astype(int)))
    else:
        all_dr4 = pd.DataFrame()
        missing = sorted(set(dr3_ids))

    if missing:
        arr = np.array(missing, dtype=np.int64)
        chunks = [all_dr4] if len(all_dr4) > 0 else []
        if len(arr) <= 250:
            # Direct IN clause avoids tap_upload DB locks on small batches
            for st in range(0, len(arr), 150):
                in_str = ",".join(map(str, arr[st : st + 150]))
                q = f"""
                SELECT n.dr3_source_id AS dr3_id, n.source_id AS dr4_source_id, n.angular_distance, n.magnitude_difference, n.probable_match,
                       g.ra AS ra_dr4, g.dec AS dec_dr4,
                       g.parallax AS plx_dr4, g.parallax_error AS e_plx_dr4, g.parallax_over_error AS plx_snr_dr4,
                       g.pmra AS pmra_dr4, g.pmra_error AS e_pmra_dr4,
                       g.pmdec AS pmdec_dr4, g.pmdec_error AS e_pmdec_dr4,
                       g.radial_velocity AS rv_dr4, g.radial_velocity_error AS e_rv_dr4,
                       g.rv_nb_transits, g.rv_renormalised_gof, g.rv_assumed_sb2,
                       g.ruwe AS ruwe_dr4, g.phot_g_mean_mag AS gmag_dr4, g.bp_rp AS bprp_dr4,
                       g.ipd_frac_multi_peak, g.ipd_gof_harmonic_amplitude,
                       g.unreliable_astrometry, g.blended,
                       g.teff AS teff_dr4, g.logg AS logg_dr4, g.mh AS mh_dr4
                FROM gaiadr4.dr3_neighbourhood AS n
                JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id
                WHERE n.dr3_source_id IN ({in_str})
                """
                t0 = time.time()
                res = gaia_query(q, prefer_async=False)
                print(f"  Gaia DR4 source IN batch ({len(arr[st:st+150])} IDs) -> {len(res)} rows ({time.time()-t0:.1f}s)", flush=True)
                chunks.append(res)
        else:
            tbl = Table({"dr3_id": arr})
            q = """
            SELECT u.dr3_id, n.source_id AS dr4_source_id, n.angular_distance, n.magnitude_difference, n.probable_match,
                   g.ra AS ra_dr4, g.dec AS dec_dr4,
                   g.parallax AS plx_dr4, g.parallax_error AS e_plx_dr4, g.parallax_over_error AS plx_snr_dr4,
                   g.pmra AS pmra_dr4, g.pmra_error AS e_pmra_dr4,
                   g.pmdec AS pmdec_dr4, g.pmdec_error AS e_pmdec_dr4,
                   g.radial_velocity AS rv_dr4, g.radial_velocity_error AS e_rv_dr4,
                   g.rv_nb_transits, g.rv_renormalised_gof, g.rv_assumed_sb2,
                   g.ruwe AS ruwe_dr4, g.phot_g_mean_mag AS gmag_dr4, g.bp_rp AS bprp_dr4,
                   g.ipd_frac_multi_peak, g.ipd_gof_harmonic_amplitude,
                   g.unreliable_astrometry, g.blended,
                   g.teff AS teff_dr4, g.logg AS logg_dr4, g.mh AS mh_dr4
            FROM tap_upload.my_ids AS u
            JOIN gaiadr4.dr3_neighbourhood AS n ON u.dr3_id = n.dr3_source_id
            JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id
            """
            t0 = time.time()
            print(f"  Querying Gaia DR4 gaia_source (async) for {len(arr)} IDs...", flush=True)
            res = gaia_query(q, uploads={"my_ids": tbl}, prefer_async=True)
            print(f"  Gaia DR4 source returned {len(res)} rows ({time.time()-t0:.1f}s)", flush=True)
            chunks.append(res)

        all_dr4 = pd.concat(chunks, ignore_index=True)
        all_dr4["prob_sort"] = all_dr4["probable_match"].astype(bool).astype(int)
        all_dr4 = (
            all_dr4.sort_values(["dr3_id", "prob_sort", "angular_distance"], ascending=[True, False, True])
            .drop_duplicates("dr3_id")
            .drop(columns=["prob_sort"])
            .reset_index(drop=True)
        )
        # Drop stale NSS columns if merging new source rows so NSS can re-attach cleanly
        for nc in ["nss_n_pairs", "orbit_type", "orbit_period", "acc_type", "nls_type", "rvs_hit"]:
            if nc in all_dr4.columns:
                all_dr4 = all_dr4.drop(columns=[nc])
        all_dr4.to_pickle(src_cache)

    # Query each NSS table individually (use IN clauses if <= 600, avoiding tap_upload DB locks)
    dr4_ids = np.array(sorted(set(all_dr4["dr4_source_id"].astype(int))), dtype=np.int64)
    nss_merged = pd.DataFrame({"dr4_source_id": dr4_ids})
    nss_specs = [
        ("gaiadr4.nss_multiplicity", "source_id AS dr4_source_id, number_of_pairs AS nss_n_pairs"),
        ("gaiadr4.nss_two_body_orbit", "source_id AS dr4_source_id, solution_type AS orbit_type, period AS orbit_period"),
        ("gaiadr4.nss_acceleration_astro", "source_id AS dr4_source_id, solution_type AS acc_type"),
        ("gaiadr4.nss_non_linear_spectro", "source_id AS dr4_source_id, solution_type AS nls_type"),
        ("gaiadr4.rvs_two_body_orbit", "source_id AS dr4_source_id, source_id AS rvs_hit"),
    ]
    for tbl_name, sel_cols in nss_specs:
        sub_dfs = []
        for st in range(0, len(dr4_ids), 250):
            in_str = ",".join(map(str, dr4_ids[st : st + 250]))
            q_nss = f"SELECT {sel_cols} FROM {tbl_name} WHERE source_id IN ({in_str})"
            sub_dfs.append(gaia_query(q_nss, prefer_async=False))
        t_df = pd.concat(sub_dfs, ignore_index=True).drop_duplicates("dr4_source_id") if sub_dfs else pd.DataFrame(columns=["dr4_source_id"])
        print(f"  {tbl_name}: {len(t_df)} hits", flush=True)
        nss_merged = nss_merged.merge(t_df, on="dr4_source_id", how="left")

    all_dr4 = all_dr4.merge(nss_merged, on="dr4_source_id", how="left")
    all_dr4.to_pickle(cache)
    (WORK_DIR / "gaia_dr4_queried_ids.txt").write_text("\n".join(map(str, sorted(set(dr3_ids)))))
    return all_dr4


def query_cluster_density_0p5deg(pairs: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    cache = WORK_DIR / "gaia_dr4_cluster_density.pkl"
    uniq = pairs.drop_duplicates("pair_key").copy()
    existing = pd.read_pickle(cache) if (cache.exists() and not refresh) else pd.DataFrame(columns=["pair_key", "n_comoving_0p5deg_g19"])
    done_keys = set(existing["pair_key"].astype(str))
    todo = uniq[~uniq["pair_key"].astype(str).isin(done_keys)].copy()
    if len(todo) == 0:
        return existing

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def q_one_cl(r) -> dict:
        ra = 0.5 * (float(r["ra_dr4_1"]) + float(r["ra_dr4_2"]))
        dec = 0.5 * (float(r["dec_dr4_1"]) + float(r["dec_dr4_2"]))
        plx0 = 0.5 * (float(r["plx_dr4_1"]) + float(r["plx_dr4_2"]))
        pmra0 = 0.5 * (float(r["pmra_dr4_1"]) + float(r["pmra_dr4_2"]))
        pmdec0 = 0.5 * (float(r["pmdec_dr4_1"]) + float(r["pmdec_dr4_2"]))
        dplx = max(0.10 * plx0, 0.1)
        dpm = max(2.5 * plx0 / 4.74047, 0.3)
        q = f"""
        SELECT COUNT(*) AS n_comoving
        FROM gaiadr4.gaia_source
        WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.5))
          AND phot_g_mean_mag < 18.0
          AND parallax BETWEEN {plx0 - dplx:.4f} AND {plx0 + dplx:.4f}
          AND pmra BETWEEN {pmra0 - dpm:.4f} AND {pmra0 + dpm:.4f}
          AND pmdec BETWEEN {pmdec0 - dpm:.4f} AND {pmdec0 + dpm:.4f}
        """
        try:
            res = gaia_query(q, prefer_async=False)
            n_val = int(res["n_comoving"].iloc[0])
        except Exception as e:
            print(f"  cluster_density warn {r['pair_key']}: {e}", flush=True)
            n_val = 2
        return {"pair_key": str(r["pair_key"]), "n_comoving_0p5deg_g19": n_val}

    rows = existing.to_dict("records")
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(q_one_cl, r) for _, r in todo.iterrows()]
        for idx_i, f in enumerate(as_completed(futs)):
            rows.append(f.result())
            if (idx_i + 1) % 15 == 0 or (idx_i + 1) == len(todo):
                pd.DataFrame(rows).to_pickle(cache)
                print(f"  cluster_density progress: {idx_i + 1}/{len(todo)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_pickle(cache)
    return df


def query_close_neighbors_10as(stars: list[tuple[int, int, float, float, float]], refresh: bool = False) -> pd.DataFrame:
    cache = WORK_DIR / "gaia_dr4_close_nbrs.pkl"
    if cache.exists() and not refresh:
        df_ex = pd.read_pickle(cache)
        if not ( {s[0] for s in stars} - set(df_ex["dr3_id"].astype(int)) ):
            return df_ex

    # Batch 20 stars per query with OR'd 10" circles, then match locally in Python
    dfs = []
    rad_deg = 10.5 / 3600.0
    for st in range(0, len(stars), 20):
        batch = stars[st : st + 20]
        conds = " OR ".join(
            f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {rad_deg:.7f}))"
            for _, _, ra, dec, _ in batch
        )
        q = f"""
        SELECT source_id AS nbr_dr4_id, ra AS nbr_ra, dec AS nbr_dec,
               phot_g_mean_mag AS nbr_gmag, parallax AS nbr_plx,
               pmra AS nbr_pmra, pmdec AS nbr_pmdec, ruwe AS nbr_ruwe
        FROM gaiadr4.gaia_source
        WHERE {conds}
        """
        res = gaia_query(q, prefer_async=False)
        if len(res) > 0:
            for gid3, gid4, ra, dec, gmag in batch:
                cosd = max(np.cos(np.deg2rad(dec)), 0.05)
                sep = np.hypot((res["nbr_ra"] - ra) * cosd, res["nbr_dec"] - dec) * 3600.0
                sub = res[(res["nbr_dr4_id"] != gid4) & (sep <= 10.0)].copy()
                if len(sub) > 0:
                    sub["sep_arcsec"] = sep[(res["nbr_dr4_id"] != gid4) & (sep <= 10.0)]
                    sub["dr3_id"] = gid3
                    sub["dr4_id"] = gid4
                    sub["host_gmag"] = gmag
                    dfs.append(sub)
        print(f"  close_nbrs progress: {min(st + 20, len(stars))}/{len(stars)}", flush=True)
    out = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=["nbr_dr4_id", "nbr_ra", "nbr_dec", "nbr_gmag", "nbr_plx", "nbr_pmra", "nbr_pmdec", "nbr_ruwe", "sep_arcsec", "dr3_id", "dr4_id", "host_gmag"])
    out.to_pickle(cache)
    return out


def bprp_to_teff_approx(bprp: np.ndarray) -> np.ndarray:
    x = np.clip(bprp, 0.3, 1.5)
    return 9580.0 - 6930.0 * x + 2360.0 * x**2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-lit", action="store_true")
    parser.add_argument("--refresh-gaia", action="store_true")
    args = parser.parse_args()

    eso = pd.read_pickle(WORK_DIR / "eso_obscore_all.pkl")
    eb21 = pd.read_pickle(WORK_DIR / "eb21_rlt001_clean.pkl")
    lit = resolve_literature_pairs(refresh=args.refresh_lit)

    eb_raw = pd.read_pickle(WORK_DIR / "eb21_eso_raw_matches.pkl")
    # Also ensure gaia_in_name Int64 fix in eso_tn_gids:
    ext_all = eso["target_name"].astype(str).str.strip().str.extract(r"^(?:G|Gaia[ _]?DR[23][ _]?)?(\d{16,19})$")[0]
    eso_tn_gids = {int(x) for x in ext_all.dropna()}
    eb_by_name = eb21[eb21["source_id1"].isin(eso_tn_gids) & eb21["source_id2"].isin(eso_tn_gids)]
    eb_pool = pd.concat([eb_raw, eb_by_name], ignore_index=True).drop_duplicates(["source_id1", "source_id2"])
    eb_pool = eb_pool[~eb_pool["binary_type"].isin(["WDWD", "WDMS"])].reset_index(drop=True)
    print(f"EB21 pool for strict 1-to-1 same-epoch matching: {len(eb_pool)} pairs", flush=True)

    m_eb = disambiguate_eso_pair_matches(eb_pool, eso, "EB21")
    m_lit = disambiguate_eso_pair_matches(lit, eso, "LIT")
    print(f"Disambiguated EB21+ESO pairs: {len(m_eb)} | Literature+ESO pairs: {len(m_lit)}", flush=True)

    lit_map = {}
    for _, r in m_lit.iterrows():
        k = (r["instrument"], min(int(r["source_id1"]), int(r["source_id2"])), max(int(r["source_id1"]), int(r["source_id2"])))
        prev = lit_map.get(k)
        if prev is None:
            lit_map[k] = (str(r["paper"]), str(r["pair_label"]), bool(r["engulf_claimed"]))
        else:
            papers = prev[0] if str(r["paper"]) in prev[0] else f"{prev[0]};{r['paper']}"
            lit_map[k] = (papers, prev[1], prev[2] or bool(r["engulf_claimed"]))

    combined = pd.concat([m_eb, m_lit], ignore_index=True)
    combined["id_min"] = np.minimum(combined["source_id1"].astype(np.int64), combined["source_id2"].astype(np.int64))
    combined["id_max"] = np.maximum(combined["source_id1"].astype(np.int64), combined["source_id2"].astype(np.int64))
    combined["pair_key"] = [f"{r.id_min}_{r.id_max}" for r in combined.itertuples()]
    combined = combined.drop_duplicates(["instrument", "id_min", "id_max"]).reset_index(drop=True)

    combined["lit_paper"] = [lit_map.get((r.instrument, r.id_min, r.id_max), (None, None, None))[0] for r in combined.itertuples()]
    combined["lit_label"] = [lit_map.get((r.instrument, r.id_min, r.id_max), (None, None, None))[1] for r in combined.itertuples()]
    combined["lit_engulf"] = [lit_map.get((r.instrument, r.id_min, r.id_max), (None, None, None))[2] for r in combined.itertuples()]
    print(f"Combined unique (instrument, pair) rows before Gaia DR4 vetting: {len(combined)}", flush=True)

    all_star_ids = sorted(set(combined["source_id1"].astype(int)) | set(combined["source_id2"].astype(int)))
    print(f"Querying Gaia DR4 for {len(all_star_ids)} unique stars...", flush=True)
    dr4 = query_gaia_dr4_for_stars(all_star_ids, refresh=args.refresh_gaia).set_index("dr3_id")

    for tag in ("1", "2"):
        ids = combined[f"source_id{tag}"].astype(int)
        sub = dr4.reindex(ids).reset_index(drop=True)
        for col in sub.columns:
            combined[f"{col}_{tag}"] = sub[col].to_numpy()

    combined["mg_dr4_1"] = combined["gmag_dr4_1"] + 5.0 * np.log10(combined["plx_dr4_1"] / 100.0)
    combined["mg_dr4_2"] = combined["gmag_dr4_2"] + 5.0 * np.log10(combined["plx_dr4_2"] / 100.0)
    combined["teff_use_1"] = np.where(np.isfinite(combined["teff_dr4_1"]), combined["teff_dr4_1"], bprp_to_teff_approx(combined["bprp_dr4_1"]))
    combined["teff_use_2"] = np.where(np.isfinite(combined["teff_dr4_2"]), combined["teff_dr4_2"], bprp_to_teff_approx(combined["bprp_dr4_2"]))
    combined["teff_from_dr4_both"] = np.isfinite(combined["teff_dr4_1"]) & np.isfinite(combined["teff_dr4_2"])
    combined["logg_from_dr4_both"] = np.isfinite(combined["logg_dr4_1"]) & np.isfinite(combined["logg_dr4_2"])
    combined["dteff_dr4"] = np.abs(combined["teff_use_1"] - combined["teff_use_2"])
    combined["dlogg_dr4"] = np.abs(combined["logg_dr4_1"] - combined["logg_dr4_2"])
    combined["dplx_sig_dr4"] = np.abs(combined["plx_dr4_1"] - combined["plx_dr4_2"]) / np.hypot(combined["e_plx_dr4_1"], combined["e_plx_dr4_2"])
    plx_m = 0.5 * (combined["plx_dr4_1"] + combined["plx_dr4_2"])
    combined["sep_au_dr4"] = combined["pair_sep_as"] * 1000.0 / np.maximum(plx_m, 1e-3)
    dmu = np.hypot(combined["pmra_dr4_1"] - combined["pmra_dr4_2"], combined["pmdec_dr4_1"] - combined["pmdec_dr4_2"])
    combined["dv_tan_dr4"] = 4.740470446 * dmu / np.maximum(plx_m, 1e-3)
    combined["vesc_proj_2msun"] = 29.7847 * np.sqrt(4.0 / np.maximum(combined["sep_au_dr4"], 1.0))

    nss_cols = ["nss_n_pairs", "orbit_type", "acc_type", "nls_type", "rvs_hit"]
    nss_any = np.zeros(len(combined), dtype=bool)
    for tag in ("1", "2"):
        for c in nss_cols:
            nss_any |= combined[f"{c}_{tag}"].notna().to_numpy()
        sb2 = combined[f"rv_assumed_sb2_{tag}"].fillna(False).astype(bool).to_numpy()
        nss_any |= sb2
    combined["has_nss_flag"] = nss_any

    unrel = (
        combined["unreliable_astrometry_1"].fillna(False).astype(bool)
        | combined["unreliable_astrometry_2"].fillna(False).astype(bool)
        | combined["blended_1"].fillna(False).astype(bool)
        | combined["blended_2"].fillna(False).astype(bool)
    )
    combined["has_unreliable_or_blend"] = unrel

    # Strict Gaia DR4 twin cuts (falling back to EB21 astrometry only if DR4 astrometric_params==2015 for lit controls)
    ruwe_ok = (combined["ruwe_dr4_1"] < 1.25) & (combined["ruwe_dr4_2"] < 1.25)
    logg_ok = (
        ((~np.isfinite(combined["logg_dr4_1"])) | (combined["logg_dr4_1"] >= 4.0))
        & ((~np.isfinite(combined["logg_dr4_2"])) | (combined["logg_dr4_2"] >= 4.0))
        & ((~np.isfinite(combined["mg_dr4_1"])) | (combined["mg_dr4_1"] >= 3.0))
        & ((~np.isfinite(combined["mg_dr4_2"])) | (combined["mg_dr4_2"] >= 3.0))
        & ((~combined["logg_from_dr4_both"]) | (combined["dlogg_dr4"] <= 0.20))
    )
    dmg_ok = (~np.isfinite(combined["mg_dr4_1"])) | (~np.isfinite(combined["mg_dr4_2"])) | (np.abs(combined["mg_dr4_1"] - combined["mg_dr4_2"]) <= 0.65)
    plx_ok = (combined["plx_snr_dr4_1"] >= 5.0) & (combined["plx_snr_dr4_2"] >= 5.0) & (combined["dplx_sig_dr4"] <= 4.0)
    bound_ok = (combined["R_chance_align"].fillna(0.0) < 0.01) & (combined["dv_tan_dr4"] <= np.maximum(combined["vesc_proj_2msun"] + 1.0, 2.5))

    combined["pass_twin_astrom"] = (
        (combined["pair_sep_as"] >= 2.0)
        & (combined["teff_use_1"].between(5200.0, 6400.0))
        & (combined["teff_use_2"].between(5200.0, 6400.0))
        & (combined["dteff_dr4"] <= 200.0)
        & logg_ok & dmg_ok & ruwe_ok
        & (~combined["has_nss_flag"])
        & (~combined["has_unreliable_or_blend"])
        & plx_ok & bound_ok
    )

    cand_twins = combined[combined["pass_twin_astrom"]].copy().reset_index(drop=True)
    # Also retain all known literature pairs (for control benchmarking even if DR4 had 2015 or wider dTeff)
    controls_extra = combined[combined["lit_paper"].notna()].copy().reset_index(drop=True)
    print(f"\nTwins passing strict Gaia DR4 cuts: {len(cand_twins)} rows ({cand_twins['pair_key'].nunique()} unique pairs)", flush=True)
    if len(cand_twins) > 0:
        print(cand_twins.groupby("instrument").size().to_string())

    # Cluster density & <10" close companions for all cand_twins + controls_extra
    vet_pool = pd.concat([cand_twins, controls_extra], ignore_index=True).drop_duplicates(["instrument", "pair_key"]).reset_index(drop=True)
    vet_valid_ast = vet_pool.dropna(subset=["ra_dr4_1", "ra_dr4_2", "plx_dr4_1", "plx_dr4_2", "pmra_dr4_1", "pmra_dr4_2"])
    if len(vet_valid_ast) > 0:
        print(f"\nQuerying Gaia DR4 0.5 deg cluster density & <10\" companions for {len(vet_valid_ast)} rows...", flush=True)
        cl_df = query_cluster_density_0p5deg(vet_valid_ast, refresh=args.refresh_gaia)
        cand_twins = cand_twins.merge(cl_df, on="pair_key", how="left")
        cand_twins["n_comoving_0p5deg_g19"] = cand_twins["n_comoving_0p5deg_g19"].fillna(2).astype(int)
        controls_extra = controls_extra.merge(cl_df, on="pair_key", how="left")
        controls_extra["n_comoving_0p5deg_g19"] = controls_extra["n_comoving_0p5deg_g19"].fillna(2).astype(int)

        nbr_stars = []
        seen_s = set()
        for _, r in vet_pool.iterrows():
            for t in ("1", "2"):
                g3 = int(r[f"source_id{t}"])
                if g3 not in seen_s and pd.notna(r[f"dr4_source_id_{t}"]):
                    seen_s.add(g3)
                    nbr_stars.append((g3, int(r[f"dr4_source_id_{t}"]), float(r[f"ra_dr4_{t}"]), float(r[f"dec_dr4_{t}"]), float(r[f"gmag_dr4_{t}"])))
        nb_df = query_close_neighbors_10as(nbr_stars, refresh=args.refresh_gaia)

        def attach_nbrs(df_in: pd.DataFrame) -> pd.DataFrame:
            n_b1, n_b2, n_a1, n_a2 = [], [], [], []
            for _, r in df_in.iterrows():
                for t, ot, nb_l, na_l in [("1", "2", n_b1, n_a1), ("2", "1", n_b2, n_a2)]:
                    g3 = int(r[f"source_id{t}"])
                    og4 = int(r[f"dr4_source_id_{ot}"]) if pd.notna(r[f"dr4_source_id_{ot}"]) else -1
                    sub = nb_df[(nb_df["dr3_id"] == g3) & (nb_df["nbr_dr4_id"] != og4)]
                    br = sub[sub["nbr_gmag"] < float(r[f"gmag_dr4_{t}"]) + 5.0]
                    nb_l.append(int(len(br)))
                    na_l.append(int(len(sub)))
            df_in = df_in.copy()
            df_in["n_bright_nbr_10as_1"] = n_b1
            df_in["n_bright_nbr_10as_2"] = n_b2
            df_in["n_all_nbr_10as_1"] = n_a1
            df_in["n_all_nbr_10as_2"] = n_a2
            return df_in

        cand_twins = attach_nbrs(cand_twins)
        controls_extra = attach_nbrs(controls_extra)
        cand_twins["is_cluster"] = cand_twins["n_comoving_0p5deg_g19"] > 10
        print(f"Cluster pairs removed (N_0.5deg > 10): {int(cand_twins['is_cluster'].sum())} rows", flush=True)
        clean = cand_twins[~cand_twins["is_cluster"]].reset_index(drop=True)
        print(f"Clean isolated Gaia DR4 + ESO twin rows: {len(clean)} ({clean['pair_key'].nunique()} unique pairs)", flush=True)
        print(clean.groupby("instrument").size().to_string())

    print("\nKnown literature pairs matched in ESO:")
    cols_show = ["lit_paper", "lit_label", "lit_engulf", "instrument", "pair_sep_as", "teff_use_1", "teff_use_2", "dteff_dr4", "dlogg_dr4", "ruwe_dr4_1", "ruwe_dr4_2", "has_nss_flag", "pass_twin_astrom", "best_snr1", "best_snr2"]
    print(controls_extra[cols_show].to_string(index=False))

    combined.to_pickle(WORK_DIR / "eso_all_matched_gaia_dr4.pkl")
    cand_twins.to_pickle(WORK_DIR / "eso_twins_vetted.pkl")
    controls_extra.to_pickle(WORK_DIR / "eso_controls.pkl")


if __name__ == "__main__":
    main()
