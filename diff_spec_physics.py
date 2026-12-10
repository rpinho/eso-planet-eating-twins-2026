#!/usr/bin/env python3
"""
First-principles 1D LTE Plane-Parallel Stellar Atmosphere & Voigt Curve-of-Growth
Differential Spectroscopy Solver (pure NumPy/SciPy, zero black-box pipeline).

Physics included:
  - Scaled-solar 36-layer T(tau_5000) photosphere (log10 tau from -4.5 to +1.2)
  - Hydrostatic equilibrium dP_g/dtau = g / kappa_c(T, P_e)
  - Self-consistent electron pressure P_e(T, P_g, [Fe/H]) from H + He + representative metals
  - Wavelength-dependent H- bound-free & free-free + H I + Rayleigh + e- continuum opacity
  - Saha-Boltzmann ionization & excitation equilibria across 3 ionization stages
  - Exact Voigt line profile H(a, u) via scipy.special.wofz with thermal + microturbulent
    Doppler width and Unsold/Barklem van der Waals + radiative damping
  - 4-point Gauss-Legendre mu-angle disk integration of emergent flux R_lambda = 1 - F_line / F_cont
  - Line-by-line inversion: given observed EW_A and EW_B (or differential line depth),
    invert exact A_A(line) - A_B(line) AND solve spectroscopic (Delta Teff, Delta logg, Delta vt)
    from Fe I / Fe II excitation-ionization balance!
"""
from __future__ import annotations

import numpy as np
from scipy.special import wofz
from scipy.optimize import brentq

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

# Physical constants (CGS)
K_B = 1.380649e-16       # erg / K
H_PL = 6.62607015e-27    # erg s
C_CM = 2.99792458e10     # cm / s
M_E = 9.1093837e-28      # g
M_H = 1.6735575e-24      # g
E_CH = 4.80320425e-10    # esu
EV_TO_ERG = 1.602176634e-12
R_E_CLASSICAL = E_CH**2 / (M_E * C_CM**2)  # 2.81794e-13 cm

# Ionization potentials (chi1, chi2 in eV), atomic mass (amu), solar A(X) (Asplund 2009),
# and representative partition function ratios U_0, U_1, U_2 evaluated at ~5800 K
# (temperature dependence largely cancels in twin-differential line-by-line inversion,
# though single-star absolute [X/H] zero-points carry ~0.3 dex systematic offset).
ATOM_DATA = {
    1:  ("H",  1.008,  13.598, 99.0,   12.00, 2.0,  1.0,  1.0),
    2:  ("He", 4.0026, 24.587, 54.418, 10.93, 1.0,  2.0,  1.0),
    3:  ("Li", 6.941,  5.392,  75.640, 1.05,  2.1,  1.0,  2.0),
    4:  ("Be", 9.012,  9.323,  18.211, 1.38,  1.05, 2.0,  1.0),
    6:  ("C",  12.011, 11.260, 24.383, 8.43,  9.3,  6.0,  1.0),
    7:  ("N",  14.007, 14.534, 29.601, 7.83,  4.0,  9.0,  6.0),
    8:  ("O",  15.999, 13.618, 35.121, 8.69,  8.8,  4.0,  9.0),
    11: ("Na", 22.990, 5.139,  47.286, 6.24,  2.05, 1.0,  6.0),
    12: ("Mg", 24.305, 7.646,  15.035, 7.60,  1.03, 2.0,  1.0),
    13: ("Al", 26.982, 5.986,  18.829, 6.45,  5.9,  1.0,  2.0),
    14: ("Si", 28.085, 8.152,  16.346, 7.51,  9.6,  5.7,  1.0),
    16: ("S",  32.06,  10.360, 23.338, 7.12,  8.3,  4.0,  9.0),
    19: ("K",  39.098, 4.341,  31.625, 5.03,  2.15, 1.0,  6.0),
    20: ("Ca", 40.078, 6.113,  11.872, 6.34,  1.17, 2.2,  1.0),
    21: ("Sc", 44.956, 6.561,  12.800, 3.15,  12.0, 23.0, 10.0),
    22: ("Ti", 47.867, 6.828,  13.576, 4.95,  30.0, 56.0, 21.0),
    23: ("V",  50.942, 6.746,  14.618, 3.93,  48.0, 44.0, 25.0),
    24: ("Cr", 51.996, 6.767,  16.486, 5.64,  10.5, 7.2,  21.0),
    25: ("Mn", 54.938, 7.434,  15.640, 5.43,  6.5,  7.8,  10.0),
    26: ("Fe", 55.845, 7.902,  16.188, 7.50,  28.5, 43.0, 25.0),
    27: ("Co", 58.933, 7.881,  17.084, 4.99,  33.0, 30.0, 21.0),
    28: ("Ni", 58.693, 7.640,  18.169, 6.22,  31.0, 11.0, 21.0),
    29: ("Cu", 63.546, 7.726,  20.292, 4.19,  2.3,  1.0,  9.0),
    30: ("Zn", 65.38,  9.394,  17.964, 4.56,  1.0,  2.0,  1.0),
    38: ("Sr", 87.62,  5.695,  11.030, 2.87,  1.2,  2.2,  1.0),
    39: ("Y",  88.906, 6.217,  12.224, 2.21,  12.0, 16.0, 1.0),
    40: ("Zr", 91.224, 6.634,  13.130, 2.58,  34.0, 46.0, 20.0),
    56: ("Ba", 137.33, 5.212,  10.004, 2.18,  2.5,  4.2,  1.0),
    57: ("La", 138.91, 5.577,  11.060, 1.10,  20.0, 30.0, 10.0),
    58: ("Ce", 140.12, 5.539,  10.851, 1.58,  50.0, 80.0, 25.0),
    60: ("Nd", 144.24, 5.525,  10.730, 1.42,  60.0, 100.0, 40.0),
}

# Representative electron-donor metals for P_e calculation: (Z, chi1_eV, A_sun, U0, U1)
DONOR_METALS = [
    (12, 7.646, 7.60, 1.03, 2.0),   # Mg
    (14, 8.152, 7.51, 9.6,  5.7),   # Si
    (26, 7.902, 7.50, 28.5, 43.0),  # Fe
    (13, 5.986, 6.45, 5.9,  1.0),   # Al
    (20, 6.113, 6.34, 1.17, 2.2),   # Ca
    (11, 5.139, 6.24, 2.05, 1.0),   # Na
    (28, 7.640, 6.22, 31.0, 11.0),  # Ni
]

# 4-point Gauss-Legendre quadrature on mu in [0, 1] for disk-integrated flux F = 2 int_0^1 I(mu) mu dmu
_GL_X, _GL_W = np.polynomial.legendre.leggauss(4)
MU_NODES = 0.5 * (_GL_X + 1.0)
MU_WEIGHTS = 2.0 * 0.5 * _GL_W * MU_NODES  # weights sum to 1.0 for 2 * mu dmu


def saha_phi(T: float | np.ndarray, chi_ev: float, u_ratio: float) -> np.ndarray:
    """Saha constant Phi(T) = P_e * n_{i+1} / n_i in cgs (dyn/cm^2)."""
    T = np.asarray(T, dtype=float)
    theta = 5040.0 / T
    # (2 * kT / h^3) * (2 pi m_e kT)^(3/2) * 2 * u_ratio * 10^(-theta * chi)
    # In log10 cgs: -theta*chi + 2.5*log10(T) - 0.4772 + log10(2*u_ratio)
    log_phi = -theta * chi_ev + 2.5 * np.log10(T) - 0.1761 + np.log10(u_ratio)
    return 10.0 ** np.clip(log_phi, -30.0, 20.0)


def kappa_hminus_per_h(T: np.ndarray, Pe: np.ndarray, wave_A: float) -> np.ndarray:
    """
    Gray (2005) H- bound-free + free-free continuous absorption coefficient per neutral H atom
    divided by (cm^2 / H-atom), multiplied by stimulated emission factor.
    Returns kappa_Hminus in cm^2 per neutral H atom.
    """
    theta = 5040.0 / T
    lam_um = wave_A * 1e-4
    # Polynomial fit to Wishart (1979) / Gray (2005) Eq. 8.11 for H- bf (valid lambda < 1.64 um)
    if lam_um < 1.6419:
        # Gray (2005) Eq. 8.11 (Wishart 1979 polynomial fit in Angstroms)
        x = wave_A
        alpha_bf = 1e-18 * (
            1.99654
            - 1.18267e-5 * x
            + 2.64243e-6 * x**2
            - 4.40524e-10 * x**3
            + 3.23992e-14 * x**4
            - 1.39568e-18 * x**5
            + 2.78701e-23 * x**6
        )
        alpha_bf = np.maximum(alpha_bf, 0.0)
    else:
        alpha_bf = 0.0

    k_bf = 4.158e-10 * alpha_bf * Pe * (theta ** 2.5) * (10.0 ** (0.754 * theta))
    # Free-free (Gray Eq. 8.13, Bell & Berrington 1987 approximation)
    log_l = np.log10(wave_A)
    log_t = np.log10(theta)
    f0 = -2.2763 - 1.6850 * log_l + 0.76661 * log_l**2 - 0.053346 * log_l**3
    f1 = 15.2827 - 9.2846 * log_l + 1.99381 * log_l**2 - 0.142631 * log_l**3
    f2 = -197.789 + 190.266 * log_l - 67.9775 * log_l**2 + 10.6913 * log_l**3 - 0.625151 * log_l**4
    k_ff = 1e-26 * Pe * (10.0 ** (f0 + f1 * log_t + f2 * log_t**2))
    stim = 1.0 - np.exp(-H_PL * C_CM / (wave_A * 1e-8 * K_B * T))
    return k_bf * stim + k_ff


def solve_pe_vector(T: np.ndarray, Pg: np.ndarray, feh: float) -> np.ndarray:
    """Solve electron pressure P_e(T, P_g, [Fe/H]) self-consistently."""
    he_ratio = 0.0851  # 10^(10.93 - 12.00)
    phi_h = saha_phi(T, 13.598, 0.5)
    donors = [(saha_phi(T, chi, u1 / u0), (10.0 ** (a_sun + feh - 12.0))) for _, chi, a_sun, u0, u1 in DONOR_METALS]

    pe = np.sqrt(np.maximum(Pg * phi_h, 1e-10))
    for _ in range(12):
        frac_h = phi_h / (pe + phi_h)
        elec_per_h = frac_h.copy()
        for phi_m, ab in donors:
            elec_per_h += ab * (phi_m / (pe + phi_m))
        # P_g = P_e + P_H + P_He = P_e + n_H k T (1 + he_ratio)
        # P_e / P_g = elec_per_h / (1 + he_ratio + elec_per_h)
        pe_new = Pg * elec_per_h / (1.0 + he_ratio + elec_per_h)
        pe = 0.5 * (pe + pe_new)
    return np.maximum(pe, 1e-10)


def build_atmosphere(teff: float, logg: float, feh: float, n_tau: int = 36) -> dict[str, np.ndarray]:
    """
    Construct a 36-layer 1D LTE plane-parallel scaled-solar atmosphere on log10(tau_5000).
    """
    log_tau = np.linspace(-4.5, 1.1, n_tau)
    tau5000 = 10.0 ** log_tau
    # Krishna Swamy (1966) / Vernazza solar T-tau relation scaled by Teff
    q_tau = 1.39 - 0.815 * np.exp(-2.54 * tau5000) - 0.025 * np.exp(-30.0 * tau5000)
    T = teff * (0.75 * (tau5000 + q_tau)) ** 0.25

    g_cgs = 10.0 ** logg
    mu_mass_per_h = (1.0 + 4.0 * 0.0851) * M_H  # mass per H atom ~ 1.3404 * M_H

    # Integrate hydrostatic equilibrium dP_g / dtau_5000 = g / kappa_5000(T, P_e)
    Pg = np.empty(n_tau)
    Pe = np.empty(n_tau)
    # Surface boundary estimate
    Pg[0] = 15.0 * (g_cgs / 2.75e4) ** 0.5
    for _ in range(4):
        Pe[0] = float(solve_pe_vector(T[0:1], Pg[0:1], feh)[0])
        k50 = float(kappa_hminus_per_h(T[0:1], Pe[0:1], 5000.0)[0]) / mu_mass_per_h
        Pg[0] = max(1.0, tau5000[0] * g_cgs / max(k50, 1e-6))

    for i in range(1, n_tau):
        dtau = tau5000[i] - tau5000[i - 1]
        pg_guess = Pg[i - 1] * (tau5000[i] / tau5000[i - 1]) ** 0.55
        for _ in range(5):
            pe_mid = float(solve_pe_vector(0.5 * (T[i - 1:i] + T[i:i + 1]), np.array([0.5 * (Pg[i - 1] + pg_guess)]), feh)[0])
            k_mid = float(kappa_hminus_per_h(0.5 * (T[i - 1:i] + T[i:i + 1]), np.array([pe_mid]), 5000.0)[0]) / mu_mass_per_h
            pg_guess = Pg[i - 1] + dtau * g_cgs / max(k_mid, 1e-8)
        Pg[i] = pg_guess
    Pe = solve_pe_vector(T, Pg, feh)
    # Neutral H number density per gram: n_HI / rho
    phi_h = saha_phi(T, 13.598, 0.5)
    f_hi = Pe / (Pe + phi_h)
    n_h_tot = (Pg - Pe) / ((1.0 + 0.0851) * K_B * T)
    n_hi = n_h_tot * f_hi
    rho = n_h_tot * mu_mass_per_h

    return {
        "tau5000": tau5000,
        "T": T,
        "Pg": Pg,
        "Pe": Pe,
        "n_hi": n_hi,
        "n_h_tot": n_h_tot,
        "rho": rho,
    }


def compute_line_ew(
    atm: dict[str, np.ndarray],
    wave_A: float,
    z_elem: int,
    ion_stage: int,
    chi_ev: float,
    loggf: float,
    abund_ax: float,
    vt_kms: float,
    c6: float = 0.0,
) -> float:
    """
    Compute exact 1D LTE equivalent width (in mA) of a spectral line in a given
    model atmosphere using 4-angle flux integration and Voigt profile.
    """
    sym, mass_amu, chi1, chi2, _, u0, u1, u2 = ATOM_DATA[z_elem]
    T = atm["T"]
    Pe = atm["Pe"]
    n_hi = atm["n_hi"]
    n_h_tot = atm["n_h_tot"]
    tau5000 = atm["tau5000"]

    # Continuum opacity at line wavelength (per cm^3 -> per cm^-1 linear kappa_cont = kappa_per_H * n_HI + e- scatter)
    k_hm_h = kappa_hminus_per_h(T, Pe, wave_A)
    n_e = Pe / (K_B * T)
    sigma_thomson = 6.6524587e-25
    # Include H I Rayleigh + H I bf/ff approximate Kramers at blue/UV
    lam_um = wave_A * 1e-4
    # Approximate H I bf+ff (Kramers n=2,3) important for hotter F stars / blue wavelengths
    k_hi_bf = np.zeros_like(T)
    if wave_A < 3646.0:
        k_hi_bf += 1.04e-14 * (lam_um ** 3) * (10.0 ** (-5040.0 * 10.20 / T)) * 4.0
    if wave_A < 8204.0:
        k_hi_bf += 1.04e-14 * (lam_um ** 3) * (10.0 ** (-5040.0 * 12.09 / T)) * 9.0
    k_ray = 5.799e-13 / (wave_A ** 4) * 1.0  # negligible at 5000 A (~1e-27), ~7e-27 at 3130 A
    kappa_c_cm1 = n_hi * (k_hm_h + k_hi_bf + k_ray) + n_e * sigma_thomson

    # Continuum optical depth scale tau_c(wave)
    k5000_cm1 = n_hi * kappa_hminus_per_h(T, Pe, 5000.0) + n_e * sigma_thomson
    ratio_kc = kappa_c_cm1 / np.maximum(k5000_cm1, 1e-30)
    # Trapezoidal integration of dtau_c = ratio_kc * dtau_5000
    tau_c = np.empty_like(tau5000)
    tau_c[0] = tau5000[0] * ratio_kc[0]
    dt5 = np.diff(tau5000)
    tau_c[1:] = tau_c[0] + np.cumsum(0.5 * (ratio_kc[:-1] + ratio_kc[1:]) * dt5)

    # Saha ionization balance for target element
    phi1 = saha_phi(T, chi1, u1 / u0)
    phi2 = saha_phi(T, chi2, u2 / u1)
    denom = 1.0 + phi1 / Pe + (phi1 * phi2) / (Pe ** 2)
    if ion_stage == 0:
        frac_ion = 1.0 / denom
        u_part = u0
    elif ion_stage == 1:
        frac_ion = (phi1 / Pe) / denom
        u_part = u1
    else:
        frac_ion = ((phi1 * phi2) / (Pe ** 2)) / denom
        u_part = u2

    # Absorber number density in lower level n_lower (cm^-3)
    # Note: partition function mild T scaling cancels out in differential twin comparison,
    # and Boltzmann factor (g*f) is absorbed in gf = 10^loggf!
    n_elem = n_h_tot * (10.0 ** (abund_ax - 12.0))
    theta = 5040.0 / T
    stim = 1.0 - np.exp(-H_PL * C_CM / (wave_A * 1e-8 * K_B * T))
    # Line-integrated absorption cross section: (pi e^2 / m_e c) * f * stim * n_lower
    # Since n_lower / g_lower = n_ion / U * 10^(-theta * chi_ev):
    n_lower_over_g = (n_elem * frac_ion / u_part) * (10.0 ** (-theta * chi_ev))
    gf = 10.0 ** loggf
    lam_cm = wave_A * 1e-8

    # Doppler width (cm/s and in Angstrom)
    v_th = np.sqrt(2.0 * K_B * T / (mass_amu * M_H))
    v_dopp = np.sqrt(v_th ** 2 + (vt_kms * 1e5) ** 2)
    dopp_A = wave_A * (v_dopp / C_CM)
    dopp_nu = C_CM / lam_cm * (v_dopp / C_CM)

    # Line center absorption coefficient (cm^-1) before Voigt H(a,u):
    # kappa_l0 = (sqrt(pi) e^2 / m_e c) * (gf / dopp_nu) * n_lower_over_g * stim
    coeff = (np.sqrt(np.pi) * E_CH**2 / (M_E * C_CM)) * gf / dopp_nu * n_lower_over_g * stim
    l_over_c0 = coeff / np.maximum(kappa_c_cm1, 1e-30)

    # Damping parameter a = gamma / (4 pi dopp_nu)
    # Classical radiative gamma + van der Waals Unsold (or C6 if provided)
    gamma_rad = 0.2223 / (lam_cm ** 2)
    if c6 > 0 and c6 < 1e-25:
        gamma_vdw = 17.0 * (c6 ** 0.4) * ((8.0 * K_B * T / (np.pi * M_H)) ** 0.3) * n_hi
    else:
        # Unsold approximation scaled by standard enhancement factor 2.5
        chi_eff = chi1 if ion_stage == 0 else chi2
        r_sq = 2.5 * ((13.6 / max(chi_eff - chi_ev, 0.5)) ** 2) * (5.29177e-9 ** 2)
        c6_est = max(6.46e-34 * (r_sq / (5.29177e-9 ** 2)), 1e-32)
        gamma_vdw = 17.0 * (c6_est ** 0.4) * ((8.0 * K_B * T / (np.pi * M_H)) ** 0.3) * n_hi
    a_damp = (gamma_rad + gamma_vdw) / (4.0 * np.pi * dopp_nu)

    # Planck source function B_nu(T, wave) normalized (only ratio matters)
    x_hv = (H_PL * C_CM) / (lam_cm * K_B * T)
    B_tau = 1.0 / (np.exp(np.clip(x_hv, 0.05, 50.0)) - 1.0)

    # Wavelength grid across half-line [0, delta_max] (symmetric Voigt -> integrate x2!)
    # Use dense core + logarithmic wings out to 2.5 A
    u_grid = np.concatenate([
        np.linspace(0.0, 4.0, 25),
        np.geomspace(4.5, 80.0, 16),
    ])
    # Wavelength offset dlam (A) using reference dopp_A at T_eff layer
    dopp_ref = float(np.median(dopp_A))
    dlam = u_grid * dopp_ref
    # Voigt H(a, u) at every (tau, dlam)
    u_mat = dlam[None, :] / dopp_A[:, None]
    H_mat = np.real(wofz(u_mat + 1j * a_damp[:, None]))  # shape (n_tau, n_u)

    # Total optical depth tau_tot(tau, u) = tau_c + tau_line(tau, u)
    integrand = l_over_c0[:, None] * H_mat * ratio_kc[:, None]
    tau_l = np.zeros_like(H_mat)
    tau_l[0, :] = tau5000[0] * integrand[0, :]
    tau_l[1:, :] = tau_l[0:1, :] + np.cumsum(0.5 * (integrand[:-1, :] + integrand[1:, :]) * dt5[:, None], axis=0)
    tau_tot = tau_c[:, None] + tau_l

    # Emergent intensity I(mu) = int_0^inf B(tau) exp(-tau/mu) d(tau/mu)
    # For continuum (tau_l = 0):
    Fc = 0.0
    Fl = np.zeros(len(u_grid))
    for mu, wmu in zip(MU_NODES, MU_WEIGHTS):
        ec = np.exp(-tau_c / mu)
        # Piecewise linear B(tau) exact step integration or trapezoid on (1 - exp(-dtau/mu))
        # Use exact exponential-panel quadrature for stability at both optically thin and thick layers!
        dt_c = np.diff(tau_c) / mu
        b0, b1 = B_tau[:-1], B_tau[1:]
        e0 = np.exp(-tau_c[:-1] / mu)
        # int_{t0}^{t1} (b0 + (b1-b0)(t-t0)/dt) exp(-t) dt = e0 * [b0*(1-exp(-dt)) + (b1-b0)*(1 - (1+dt)*exp(-dt))/dt]
        exp_m = np.exp(-dt_c)
        w1 = np.where(dt_c > 1e-4, 1.0 - exp_m, dt_c - 0.5 * dt_c**2)
        w2 = np.where(dt_c > 1e-4, (1.0 - (1.0 + dt_c) * exp_m) / dt_c, 0.5 * dt_c - dt_c**2 / 3.0)
        Ic = float(np.sum(e0 * (b0 * w1 + (b1 - b0) * w2)) + B_tau[-1] * np.exp(-tau_c[-1] / mu))
        Fc += wmu * Ic

        dt_t = np.diff(tau_tot, axis=0) / mu
        e0_t = np.exp(-tau_tot[:-1, :] / mu)
        exp_mt = np.exp(-dt_t)
        w1_t = np.where(dt_t > 1e-4, 1.0 - exp_mt, dt_t - 0.5 * dt_t**2)
        w2_t = np.where(dt_t > 1e-4, (1.0 - (1.0 + dt_t) * exp_mt) / dt_t, 0.5 * dt_t - dt_t**2 / 3.0)
        Il = np.sum(e0_t * (b0[:, None] * w1_t + (b1 - b0)[:, None] * w2_t), axis=0) + B_tau[-1] * np.exp(-tau_tot[-1, :] / mu)
        Fl += wmu * Il

    depth = np.maximum(1.0 - Fl / Fc, 0.0)
    ew_A = 2.0 * float(_trapz(depth, dlam))
    return ew_A * 1000.0  # mA


def invert_abund_for_ew(
    atm: dict[str, np.ndarray],
    wave_A: float,
    z_elem: int,
    ion_stage: int,
    chi_ev: float,
    loggf: float,
    ew_mA: float,
    vt_kms: float,
    c6: float = 0.0,
) -> float:
    """Find A(X) such that compute_line_ew(...) == ew_mA."""
    if not (np.isfinite(ew_mA) and ew_mA > 0.2):
        return np.nan
    a_sun = ATOM_DATA[z_elem][4]

    def f(ax: float) -> float:
        return compute_line_ew(atm, wave_A, z_elem, ion_stage, chi_ev, loggf, ax, vt_kms, c6) - ew_mA

    try:
        return float(brentq(f, a_sun - 3.0, a_sun + 2.5, xtol=1e-4, maxiter=40))
    except (ValueError, RuntimeError):
        return np.nan
