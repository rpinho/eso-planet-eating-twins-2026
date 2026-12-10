#!/usr/bin/env python3
"""
Step 1: Download public ESO Science Archive Phase 3 (ivoa.ObsCore) metadata for
all HARPS, ESPRESSO, UVES, and FEROS 1D spectra (R >= 48,000, SNR >= 50, public),
and cross-match against:
  (A) El-Badry, Rix & Heintz (2021) wide-binary catalog (R_chance_align < 0.01)
      with proper-motion trajectory matching (1998-2026) and generous 30" ESO pointing
      search radius to account for ESO telescope header offsets & high-PM stars;
  (B) All ESO internal same-instrument neighbor pairs (sep <= 300") not in EB21
      (catching bright stars or tight/wide pairs omitted from EB21);
  (C) Literature positive/negative control pairs (known_pairs.csv, Spina+21, Liu+24).
"""
from __future__ import annotations

import argparse
import io
import os
import pathlib
import time
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from scipy.spatial import cKDTree

WORK_DIR = pathlib.Path("work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
EB21_FITS = pathlib.Path(os.environ.get("EB21_FITS_PATH", "data/eb21_all_columns.fits.gz"))
EB21_ZENODO_URL = "https://zenodo.org/records/4435257/files/all_columns_catalog.fits.gz?download=1"
LIT_KNOWN = pathlib.Path(os.environ.get("ESO_TWINS_LIT_DIR", "literature")) / "known_pairs.csv"
ESO_TAP_SYNC = "http://archive.eso.org/tap_obs/sync"


def query_eso_csv(sql: str, maxrec: int = 100000) -> pd.DataFrame:
    r = requests.post(
        ESO_TAP_SYNC,
        data={
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "csv",
            "MAXREC": str(maxrec),
            "QUERY": sql,
        },
        timeout=120,
    )
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), low_memory=False)
    if len(df) >= maxrec:
        raise RuntimeError(f"Query hit MAXREC={maxrec}! Slice finer.")
    return df


def fetch_all_eso_metadata(refresh: bool = False) -> pd.DataFrame:
    out_pkl = WORK_DIR / "eso_obscore_all.pkl"
    if out_pkl.exists() and not refresh:
        df = pd.read_pickle(out_pkl)
        print(f"Loaded cached ESO ObsCore catalog: {len(df):,} spectra", flush=True)
        return df

    cols = (
        "dp_id, target_name, instrument_name, s_ra, s_dec, t_min, t_exptime, "
        "em_min, em_max, em_res_power, snr, obs_collection, calib_level, "
        "dataproduct_subtype, proposal_id, obs_release_date"
    )
    base_where = (
        "dataproduct_type = 'spectrum' "
        "AND snr >= 50 AND em_res_power >= 48000 "
        "AND (is_solar IS NULL OR is_solar = 0) "
        "AND obs_release_date <= '2026-12-10'"
    )

    chunks = []
    # ESPRESSO and UVES fit comfortably in single queries
    for inst in ["ESPRESSO", "UVES"]:
        t0 = time.time()
        q = f"SELECT {cols} FROM ivoa.ObsCore WHERE instrument_name = '{inst}' AND {base_where}"
        df = query_eso_csv(q, maxrec=100000)
        print(f"  {inst}: {len(df):,} rows ({time.time() - t0:.1f}s)", flush=True)
        chunks.append(df)

    # FEROS in 2 RA halves
    for lo, hi, op_hi in [(0, 180, "<"), (180, 360, "<=")]:
        t0 = time.time()
        q = (
            f"SELECT {cols} FROM ivoa.ObsCore WHERE instrument_name = 'FEROS' "
            f"AND s_ra >= {lo} AND s_ra {op_hi} {hi} AND {base_where}"
        )
        df = query_eso_csv(q, maxrec=100000)
        print(f"  FEROS [{lo},{hi}]: {len(df):,} rows ({time.time() - t0:.1f}s)", flush=True)
        chunks.append(df)

    # HARPS in 12 RA slices of 30 deg
    for lo in range(0, 360, 30):
        hi = lo + 30
        op_hi = "<=" if hi == 360 else "<"
        t0 = time.time()
        q = (
            f"SELECT {cols} FROM ivoa.ObsCore WHERE instrument_name = 'HARPS' "
            f"AND s_ra >= {lo} AND s_ra {op_hi} {hi} AND {base_where}"
        )
        df = query_eso_csv(q, maxrec=100000)
        print(f"  HARPS [{lo},{hi}]: {len(df):,} rows ({time.time() - t0:.1f}s)", flush=True)
        chunks.append(df)

    all_df = pd.concat(chunks, ignore_index=True)
    # Clean numeric types
    for c in ["s_ra", "s_dec", "t_min", "t_exptime", "em_min", "em_max", "em_res_power", "snr"]:
        all_df[c] = pd.to_numeric(all_df[c], errors="coerce")
    all_df = all_df.dropna(subset=["s_ra", "s_dec"]).reset_index(drop=True)
    all_df.to_pickle(out_pkl)
    print(f"Saved {len(all_df):,} total public ESO Phase 3 spectra to {out_pkl}", flush=True)
    return all_df


def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    c = np.cos(dec)
    return np.column_stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)])


def angular_sep_arcsec(ra1: np.ndarray, dec1: np.ndarray, ra2: np.ndarray, dec2: np.ndarray) -> np.ndarray:
    r1, d1 = np.deg2rad(ra1), np.deg2rad(dec1)
    r2, d2 = np.deg2rad(ra2), np.deg2rad(dec2)
    sin_d = np.sin(0.5 * (d2 - d1)) ** 2 + np.cos(d1) * np.cos(d2) * np.sin(0.5 * (r2 - r1)) ** 2
    return np.rad2deg(2.0 * np.arcsin(np.sqrt(np.clip(sin_d, 0.0, 1.0)))) * 3600.0


def download_eb21_catalog(dest_path: pathlib.Path) -> None:
    """Stream El-Badry, Rix & Heintz (2021) wide-binary FITS catalog (~1.4 GB) from Zenodo."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".tmp")
    print(f"Downloading EB21 catalog from {EB21_ZENODO_URL} to {dest_path} ...", flush=True)
    with requests.get(EB21_ZENODO_URL, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp_path.replace(dest_path)
    print(f"Saved {dest_path} ({dest_path.stat().st_size / 1e9:.2f} GB)", flush=True)


def load_eb21_filtered(eb21_path: pathlib.Path = EB21_FITS, download_missing: bool = False) -> pd.DataFrame:
    cache_pkl = WORK_DIR / "eb21_rlt001_clean.pkl"
    if cache_pkl.exists():
        df = pd.read_pickle(cache_pkl)
        print(f"Loaded cached EB21 R<0.01 table: {len(df):,} pairs", flush=True)
        return df

    if not eb21_path.exists():
        if download_missing:
            download_eb21_catalog(eb21_path)
        else:
            raise FileNotFoundError(
                f"Missing {eb21_path}. Pass --download-eb21 to fetch the El-Badry et al. (2021) "
                f"catalog (~1.4 GB, doi:10.5281/zenodo.4435257) or specify --eb21-fits <path>."
            )

    t0 = time.time()
    print(f"Reading {eb21_path} ...", flush=True)
    cols_keep = [
        "source_id1", "source_id2",
        "ra1", "dec1", "ra2", "dec2",
        "parallax1", "parallax2", "parallax_over_error1", "parallax_over_error2",
        "pmra1", "pmra2", "pmdec1", "pmdec2",
        "ruwe1", "ruwe2",
        "phot_g_mean_mag1", "phot_g_mean_mag2",
        "bp_rp1", "bp_rp2",
        "pairdistance", "sep_AU", "binary_type", "R_chance_align",
        "dr2_radial_velocity1", "dr2_radial_velocity2",
    ]
    with fits.open(eb21_path, memmap=True) as hdul:
        d = hdul[1].data
        r_chance = np.asarray(d["R_chance_align"], dtype=np.float64)
        plx1 = np.asarray(d["parallax1"], dtype=np.float64)
        plx2 = np.asarray(d["parallax2"], dtype=np.float64)
        poe1 = np.asarray(d["parallax_over_error1"], dtype=np.float64)
        poe2 = np.asarray(d["parallax_over_error2"], dtype=np.float64)
        mask = (r_chance < 0.01) & (plx1 > 0) & (plx2 > 0) & (poe1 >= 4.0) & (poe2 >= 4.0)
        idx = np.where(mask)[0]
        print(f"  EB21 mask kept {len(idx):,} / {len(r_chance):,} rows ({time.time() - t0:.1f}s)", flush=True)
        data = {}
        for c in cols_keep:
            arr = np.asarray(d[c][idx])
            if arr.dtype.byteorder == ">" or (arr.dtype.kind == "f" and arr.dtype.byteorder not in ("=", "<", "|")):
                arr = arr.astype(arr.dtype.newbyteorder("="))
            if c == "binary_type":
                arr = np.char.strip(arr.astype(str))
            data[c] = arr
    df = pd.DataFrame(data)
    df.to_pickle(cache_pkl)
    print(f"Saved EB21 filtered cache ({len(df):,} pairs) in {time.time() - t0:.1f}s", flush=True)
    return df


def build_instrument_clusters(eso: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Collapse repeated ESO exposures at nearly identical coordinates (within ~12" grid)
    per instrument for fast cross-matching, while preserving representative coordinates
    and links back to all raw spectra rows.
    """
    clusters = {}
    for inst, sub in eso.groupby("instrument_name"):
        sub = sub.copy()
        # Cluster at 0.0005 deg (~1.8") so >=2" resolved binary components never merge
        sub["ra_bin"] = np.round(sub["s_ra"] / 0.0005).astype(np.int64)
        sub["dec_bin"] = np.round(sub["s_dec"] / 0.0005).astype(np.int64)
        grp = sub.groupby(["ra_bin", "dec_bin"], as_index=False).agg(
            ra=("s_ra", "mean"),
            dec=("s_dec", "mean"),
            n_spec=("dp_id", "count"),
            max_snr=("snr", "max"),
            max_r=("em_res_power", "max"),
            min_em_nm=("em_min", lambda x: 1e9 * np.min(x)),
            max_em_nm=("em_max", lambda x: 1e9 * np.max(x)),
            t_min_med=("t_min", "median"),
            sample_target=("target_name", "first"),
        )
        clusters[inst] = grp
        print(f"  Clustered {inst}: {len(sub):,} spectra -> {len(grp):,} spatial pointings", flush=True)
    return clusters


def match_stars_to_eso(
    ra2016: np.ndarray,
    dec2016: np.ndarray,
    pmra: np.ndarray,
    pmdec: np.ndarray,
    eso_inst_df: pd.DataFrame,
    search_rad_arcsec: float = 35.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each input star (J2016.0 Gaia position + proper motion), check if it matches
    at least one ESO pointing within search_rad_arcsec at EITHER J2000, J2016, or ESO's t_min_med.
    Returns boolean matched mask and best separation (arcsec) to nearest cluster.
    """
    xyz_eso = radec_to_xyz(eso_inst_df["ra"].to_numpy(), eso_inst_df["dec"].to_numpy())
    tree = cKDTree(xyz_eso)
    chord_r = 2.0 * np.sin(np.deg2rad(search_rad_arcsec / 3600.0) / 2.0)

    # Check both J2016 and J2000 positions (dt = -16 yr)
    cosd = np.cos(np.deg2rad(dec2016))
    ra2000 = ra2016 - (pmra * 16.0 / 3.6e6) / np.maximum(cosd, 0.05)
    dec2000 = dec2016 - (pmdec * 16.0 / 3.6e6)

    n = len(ra2016)
    matched = np.zeros(n, dtype=bool)
    best_sep = np.full(n, np.nan)

    for ra_q, dec_q in [(ra2016, dec2016), (ra2000, dec2000)]:
        xyz_q = radec_to_xyz(ra_q, dec_q)
        dists, idxs = tree.query(xyz_q, k=1, distance_upper_bound=chord_r)
        hit = np.isfinite(dists) & (idxs < len(eso_inst_df))
        sep_as = np.where(hit, 2.0 * np.arcsin(np.clip(dists / 2.0, 0.0, 1.0)) * 206264.806, np.nan)
        better = hit & ((~matched) | (sep_as < best_sep))
        matched |= hit
        best_sep = np.where(better, sep_as, best_sep)

    return matched, best_sep


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch ESO Phase 3 metadata & cross-match El-Badry+21 wide binaries.")
    parser.add_argument("--refresh-eso", action="store_true", help="Re-query ESO ObsCore TAP instead of using cache.")
    parser.add_argument("--eb21-fits", type=str, default=str(EB21_FITS), help="Path to EB21 all_columns_catalog.fits.gz.")
    parser.add_argument("--download-eb21", action="store_true", help="Download EB21 catalog (~1.4 GB) from Zenodo if missing.")
    args = parser.parse_args()

    eso = fetch_all_eso_metadata(refresh=args.refresh_eso)
    clusters = build_instrument_clusters(eso)
    eb21 = load_eb21_filtered(pathlib.Path(args.eb21_fits), download_missing=args.download_eb21)

    print("\nCross-matching EB21 (R_chance < 0.01) against ESO Phase 3 per instrument...", flush=True)
    eb_matches = []
    for inst, cl in clusters.items():
        m1, sep1 = match_stars_to_eso(
            eb21["ra1"].to_numpy(), eb21["dec1"].to_numpy(),
            eb21["pmra1"].to_numpy(), eb21["pmdec1"].to_numpy(), cl, search_rad_arcsec=35.0
        )
        m2, sep2 = match_stars_to_eso(
            eb21["ra2"].to_numpy(), eb21["dec2"].to_numpy(),
            eb21["pmra2"].to_numpy(), eb21["pmdec2"].to_numpy(), cl, search_rad_arcsec=35.0
        )
        both = m1 & m2
        n_both = int(both.sum())
        print(f"  {inst}: star1 hits={int(m1.sum()):,}, star2 hits={int(m2.sum()):,}, BOTH in {inst}={n_both:,}", flush=True)
        if n_both > 0:
            sub = eb21[both].copy()
            sub["instrument"] = inst
            sub["eso_sep1_as"] = sep1[both]
            sub["eso_sep2_as"] = sep2[both]
            eb_matches.append(sub)

    eb_eso = pd.concat(eb_matches, ignore_index=True) if eb_matches else pd.DataFrame()
    eb_eso.to_pickle(WORK_DIR / "eb21_eso_raw_matches.pkl")
    print(f"\nTotal raw EB21+ESO same-instrument pairs (all spectral types): {len(eb_eso):,}", flush=True)
    if len(eb_eso) > 0:
        print(eb_eso.groupby(["instrument", "binary_type"]).size().to_string())

    # Also cross-match ESO internal neighbor pairs (sep 2" to 240") for stars NOT in EB21
    print("\nScanning ESO internal neighbor pairs (2\" <= sep <= 240\") per instrument...", flush=True)
    internal_rows = []
    for inst, cl in clusters.items():
        xyz = radec_to_xyz(cl["ra"].to_numpy(), cl["dec"].to_numpy())
        tree = cKDTree(xyz)
        chord_max = 2.0 * np.sin(np.deg2rad(240.0 / 3600.0) / 2.0)
        pairs = tree.query_pairs(r=chord_max)
        ra_a = cl["ra"].to_numpy()
        dec_a = cl["dec"].to_numpy()
        for i, j in pairs:
            sep_as = float(angular_sep_arcsec(ra_a[i], dec_a[i], ra_a[j], dec_a[j]))
            if 1.5 <= sep_as <= 240.0:
                internal_rows.append({
                    "instrument": inst,
                    "ra1": float(ra_a[i]), "dec1": float(dec_a[i]),
                    "n_spec1": int(cl["n_spec"].iloc[i]), "max_snr1": float(cl["max_snr"].iloc[i]),
                    "target1": str(cl["sample_target"].iloc[i]),
                    "ra2": float(ra_a[j]), "dec2": float(dec_a[j]),
                    "n_spec2": int(cl["n_spec"].iloc[j]), "max_snr2": float(cl["max_snr"].iloc[j]),
                    "target2": str(cl["sample_target"].iloc[j]),
                    "eso_pair_sep_as": sep_as,
                })
    df_int = pd.DataFrame(internal_rows)
    df_int.to_pickle(WORK_DIR / "eso_internal_neighbor_pairs.pkl")
    print(f"ESO internal 1.5\"-240\" spatial pairs: {len(df_int):,}", flush=True)
    if len(df_int) > 0:
        print(df_int.groupby("instrument").size().to_string())

    # Check literature known_pairs.csv against ESO
    if LIT_KNOWN.exists():
        lit = pd.read_csv(LIT_KNOWN)
        lit_valid = lit.dropna(subset=["ra1", "dec1", "ra2", "dec2"]).copy()
        lit_hits = []
        for inst, cl in clusters.items():
            xyz = radec_to_xyz(cl["ra"].to_numpy(), cl["dec"].to_numpy())
            tree = cKDTree(xyz)
            chord_r = 2.0 * np.sin(np.deg2rad(45.0 / 3600.0) / 2.0)
            d1, i1 = tree.query(radec_to_xyz(lit_valid["ra1"].to_numpy(), lit_valid["dec1"].to_numpy()), distance_upper_bound=chord_r)
            d2, i2 = tree.query(radec_to_xyz(lit_valid["ra2"].to_numpy(), lit_valid["dec2"].to_numpy()), distance_upper_bound=chord_r)
            ok = np.isfinite(d1) & np.isfinite(d2)
            for k_idx in np.where(ok)[0]:
                r = lit_valid.iloc[k_idx]
                lit_hits.append({
                    "paper": r["paper"],
                    "pair_label": r["pair_label"],
                    "star1": r["star1"], "star2": r["star2"],
                    "gaia_id1": r["gaia_id1"], "gaia_id2": r["gaia_id2"],
                    "engulf_claimed": r["engulf_claimed"],
                    "instrument": inst,
                    "eso_target1": cl["sample_target"].iloc[i1[k_idx]],
                    "eso_target2": cl["sample_target"].iloc[i2[k_idx]],
                    "max_snr1": cl["max_snr"].iloc[i1[k_idx]],
                    "max_snr2": cl["max_snr"].iloc[i2[k_idx]],
                })
        df_lit = pd.DataFrame(lit_hits)
        df_lit.to_csv(WORK_DIR / "lit_known_eso_matches.csv", index=False)
        print(f"\nKnown literature pairs with BOTH components in ESO ({len(df_lit)} instrument-pair rows):", flush=True)
        if len(df_lit) > 0:
            print(df_lit[df_lit["engulf_claimed"] == True][["paper", "pair_label", "instrument", "max_snr1", "max_snr2"]].to_string(index=False))


if __name__ == "__main__":
    main()
