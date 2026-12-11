# ESO Phase 3 Differential Spectroscopy Survey for Chemically Contrastive Twin Stars

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25075216.svg)](https://doi.org/10.5281/zenodo.25075216)

Reproducible Python pipeline searching public high-resolution ESO Phase 3 spectroscopy (`ESPRESSO`, `HARPS`, `UVES`, `FEROS`; $R \ge 48{,}000$) cross-matched with El-Badry et al. (2021) wide binaries, ESA Gaia DR4 astrometry/NSS vetoes, and literature control samples.

Primary candidate highlighted in this release: **`TYC 6068-1392-1 / TYC 6068-1401-1`** (`Gaia DR3/DR4 5668676409117097984 / 5668675653202854528`), reported in [REPORT_ESO_HIGHRES_TWINS.md](REPORT_ESO_HIGHRES_TWINS.md) along with out-of-sample Leave-One-Out (`LOO`) variance-inflation calibrations, goodness-of-fit diagnostics, Li systematic sensitivity tests, and scoop-risk caveats.

## Environment Setup

No virtual environment or bytecode cache is committed to keep the distribution portable. Create a fresh Python environment (`Python 3.12+` / `3.14` tested) with:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Or with standard `venv`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set `PYTHONDONTWRITEBYTECODE=1` if you want to keep working copies free of `__pycache__/`.

## Pipeline Architecture & Reproduction

- `diff_spec_physics.py`: Scaled-solar 36-layer LTE hydrostatic atmosphere + $\mathrm{H}^-$ + Voigt curve-of-growth line solver.
- `spec_measure.py`: ESO 1D FITS loader, Fe/Ti/Cr CCF radial-velocity alignment, $\mathrm{SNR}^2$ co-addition, twin-synchronized unit-continuum ($b_0=1.0$) normalization, EW measurement, and Li/Be diagnostics.
- `diff_spec_solver.py`: Differential excitation/ionization/$\xi_t$ balance solver, 2-component Li I 6707.8 Å doublet inversion, and McDonough (2003, Table 3) Bulk Earth engulfment fitter (`1.1 ppm` Bulk Earth Li).
- `01_fetch_eso_and_eb21.py`: Queries ESO Phase 3 ObsCore TAP and cross-matches El-Badry, Rix & Heintz (2021) wide binaries ($R_{\text{chance}} < 0.01$).
  - Note: Running Step 01 from a clean workspace without `work/eb21_rlt001_clean.pkl` requires the El-Badry et al. (2021) wide-binary FITS catalog (`all_columns_catalog.fits.gz`, ~1.4 GB, `doi:10.5281/zenodo.4435257`). Fetch automatically via:
    ```bash
    python 01_fetch_eso_and_eb21.py --download-eb21
    ```
    or pass an existing path via `--eb21-fits /path/to/eb21_all_columns.fits.gz`.
- `02_match_and_vet_twins.py`: Resolves literature benchmarks, matches ESO Phase 3 spectra per epoch, and vets binarity/companions via ESA Gaia DR4 TAP (`gaiadr4.gaia_source`, all 5 NSS tables, close companions, cluster density).
- `03_run_eso_diff_spectroscopy.py`: Runs the multi-worker LTE differential abundance pipeline on vetted twins and controls.
- `04_controls_calibration_and_audit.py`: Builds *a priori* non-engulfed co-natal (`N=76`) and TYC-free field doppelgänger (`N=84`) null pools, shrunk empirical inter-element covariances, strict out-of-sample LOO VIFs, `ESPRESSO`-only diagnostics, and SIMBAD TAP novelty checks.
- `06_audit_tyc6068_and_sensitivities.py`: Performs public multi-epoch (`2025-02-25`, `02-27`, `03-30`, 3-epoch co-add, `FEROS`) consistency checks, Bulk Earth $\chi^2$ goodness-of-fit tests, `ΔTeff` / `Δlog g` / `Δξ_t` / Li systematic grids, and reads FITS headers directly.
- `05_make_figures_and_report.py`: Generates `candidates_ranked.csv`, `fig1_differential_spectra_and_tc.png`, `fig2_controls_and_li_be.png`, and `REPORT_ESO_HIGHRES_TWINS.md`.

### Running Calibration, Audit, Figures, and Report

Because `.gitignore` omits large `work/*.pkl`, `work/*.npy`, and `work/fits_cache/` binary archives (and `data/eb21_all_columns.fits.gz`), a fresh `git clone` builds those caches by running Steps `01`–`04` (starting with `--download-eb21` on Step 01). When cached intermediate files in `work/` are present locally (or after running Steps 01–03), regenerate the calibration, audits, figures, and report with:

```bash
PYTHONDONTWRITEBYTECODE=1 python 04_controls_calibration_and_audit.py
PYTHONDONTWRITEBYTECODE=1 python 06_audit_tyc6068_and_sensitivities.py
PYTHONDONTWRITEBYTECODE=1 python 05_make_figures_and_report.py
```

## Archival Data Attribution

- **TYC 6068-1392-1 / TYC 6068-1401-1 Spectra:**
  - **ESO `ESPRESSO` Program `114.27GE.001`** (*"Probing gravity with wide binaries"*, PI: L. Pasquini): public epochs `2025-02-25`, `2025-02-27`, and `2025-03-30`. The follow-up `116.28NN.001` observation of this binary (`2026-04-02`, release date `2027-04-02`) is proprietary and strictly excluded.
  - **ESO `FEROS` Program `0109.A-9001(A)`** (*"Monitoring a search for detached black holes and neutron stars in binaries"*, PI: H.-W. Rix): `2022-05-09/10`.
- **Full Survey & Control Archive (`61` Public ESO Programs):** Across all 135 measured twin and control pairs (and the `Be II` verification frames), `743` used FITS spectra originate from 61 public ESO Phase 3 programs (`7 ESPRESSO`, `4 FEROS`, `42 HARPS`, `8 UVES` — complete manifest in `eso_program_attributions.csv`; `work/fits_cache/` holds `782` downloaded archival `2014–2025` files, including `39` extra candidate/control frames filtered out by instrument or overlap cuts, with zero `ADP.2026*` files). This includes `16` public `116.28NN.001` spectra from late 2025 (released `2026-10-09` through `2026-12-06`) used for 6 other `ESPRESSO` survey/control pairs.
- **External Catalogs:** ESA Gaia DR3 / DR4 (`gea.esac.esa.int`), SIMBAD (`simbad.cfa.harvard.edu`), El-Badry et al. (2021, `MNRAS 506, 2269`).

## Citation

> Pinho, R. (2026). *High-Resolution ESO Phase 3 Differential Spectroscopy Survey for Chemically Contrastive Twin Stars and Analysis of TYC 6068-1392-1 / TYC 6068-1401-1* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25075216 (Concept DOI: https://doi.org/10.5281/zenodo.25075215)
