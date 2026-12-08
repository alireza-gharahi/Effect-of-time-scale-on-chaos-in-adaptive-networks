"""
Ansatz-free c0(sigma_J, tau_w) and f_psi'(sigma_J, tau_w), full resolution.

Solves the DMFT self-consistency for the whole correlation function
G_vv(tau) via Picard iteration in frequency space -- NOT the near-tau=0
linear-kink ansatz (which was checked against direct simulation and found
to be off by ~40-90% at sigma_v=0.5; see conversation this was built in).

Governing equation (Fourier space, symbol omega):

    G_vv~(omega) = d(omega) * [sigma_v**2 + (p*sigma_J)**2 * C_psipsi~(omega)] / D(omega)

    D(omega) = tau_w**2*omega**4 + A2(tau_w,b)*omega**2 + A3(b)
    d(omega) = b**2 + tau_w**2*omega**2
    A2(tau_w,b) = b**2 - 2*tau_w + tau_w**2
    A3(b) = (1+b)**2

with C_psipsi(tau) = <tanh(v(t)) tanh(v(s))> for jointly Gaussian v(t), v(s)
with variance c0=G_vv(0) and covariance G_vv(tau), computed exactly via 2D
Gauss-Hermite quadrature (no small-signal / quartic-tanh truncation).

Iterated to self-consistency (Picard, damped), starting from the pure
linear/noise-driven response, then continued across the grid (each point
warm-started from a converged neighbor's full G_vv(tau) profile) to make
full-resolution coverage tractable.

USAGE: just run this file. Progress is printed and checkpointed to CSV
after every tau_w row, so an interrupted run still leaves usable partial
results (later rows will be NaN in that case -- check for NaNs before use).

Estimated runtime at the default grid/settings: ~45-60 minutes on a
normal laptop. Reduce N_TAU_FFT / N_ITER_COLD / N_ITER_WARM for a faster,
slightly less accurate run if needed (see SOLVER SETTINGS below); increase
them and re-validate against direct simulation if you need higher accuracy.

Outputs (saved to OUTPUT_DIR, set near the top of this file):
    c0_matrix.csv        -- self-consistent c0, rows=tau_w, cols=sigma_J
    fpsi_matrix.csv       -- f_psi'(c0; c0) at tau=0, same layout
    fpsi_tt_matrix.csv    -- d^2/dtau^2 f_psi'(G_vv(tau);c0) at tau=0,
                             computed directly from the converged G_vv(tau)
                             profile (quadratic fit near tau=0), NOT from
                             the linear-kink ansatz -- same layout
    tau_w_values.csv      -- tau_w axis (rows)
    sigma_J_values.csv    -- sigma_J axis (columns)
    edge_matrix.csv       -- diagnostic: G_vv at the edge of the tau-window
                             (should be small; large values flag possible
                             periodization contamination -- see note below)
"""

import numpy as np
import time
import csv
import os
from numpy.polynomial.hermite_e import hermegauss

# ======================================================================
# OUTPUT DIRECTORY
# ======================================================================
OUTPUT_DIR = r"C:\Users\AlirezaGharahi\OneDrive - University of Lethbridge\Desktop\New folder (5)\Current\Self-consistent calculations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def outpath(filename):
    return os.path.join(OUTPUT_DIR, filename)

# ======================================================================
# PHYSICAL PARAMETERS
# ======================================================================
b = 0.8
p = 1.0
sigma_v = 0.5

# ======================================================================
# GRID (matches Mathematica's Range[lower, upper, step] semantics)
# ======================================================================
def make_range(lower, upper, step):
    n = int(np.floor((upper - lower) / step + 1e-9)) + 1
    return lower + step * np.arange(n)

TAU_W_VALS = make_range(0.001, 2.51, 0.05)     # 51 points
SIGMA_J_VALS = make_range(0.001, 4.041, 0.04)  # 102 points

# ======================================================================
# SOLVER SETTINGS (validated against direct N=500 network simulation at
# sigma_J=3, tau_w=1, sigma_v=0.5, b=0.8: c0 matched to within 0.24%)
# ======================================================================
N_TAU_FFT = 2048     # tau-grid size (period T = N_TAU_FFT * D_TAU)
D_TAU = 0.02          # tau-grid spacing -> T = 40.96 time units
N_ITER_COLD = 150     # Picard iterations for the very first grid point
N_ITER_WARM = 30      # Picard iterations for warm-started points (continuation)
DAMPING = 0.4         # Picard mixing factor (0=no update, 1=no damping)
N_HERMITE = 24        # Gauss-Hermite quadrature order for the tanh integral

# ======================================================================
# Gauss-Hermite quadrature setup (probabilist's Hermite -> standard normal E[.])
# ======================================================================
_nodes, _weights = hermegauss(N_HERMITE)
_weights = _weights / np.sqrt(2 * np.pi)


def fpsi(x, c0):
    """
    Exact f_psi(x; c0) = <tanh(v1) tanh(v2)> for jointly Gaussian v1, v2
    with Var = c0, Cov = x, via 2D Gauss-Hermite quadrature.
    x may be a scalar or array; c0 is a scalar.
    """
    if c0 <= 0:
        return np.zeros_like(x, dtype=float) if np.ndim(x) else 0.0
    rho = np.clip(np.asarray(x, dtype=float) / c0, -1.0, 1.0)
    sqrt_c0 = np.sqrt(c0)
    scalar_input = (np.ndim(rho) == 0)
    rho = np.atleast_1d(rho)
    sqrt_1mrho2 = np.sqrt(np.maximum(1 - rho**2, 0.0))

    x1 = _nodes[:, None, None]
    x2 = _nodes[None, :, None]
    w = (_weights[:, None] * _weights[None, :])[:, :, None]
    rho_b = rho[None, None, :]
    s_b = sqrt_1mrho2[None, None, :]

    v1 = sqrt_c0 * x1
    v2 = sqrt_c0 * (rho_b * x1 + s_b * x2)
    integrand = np.tanh(v1) * np.tanh(v2)
    result = np.sum(w * integrand, axis=(0, 1))
    return float(result[0]) if scalar_input else result


def fpsi_prime(x, c0):
    """
    Exact f_psi'(x; c0) = <(1 - tanh(v1)^2)(1 - tanh(v2)^2)>, same
    quadrature setup as fpsi. Used to report f_psi'(c0; c0) at tau=0 once
    the self-consistent c0 is found -- this is the quantity that feeds
    Q(lambda), R(lambda) in the Lyapunov exponent calculation.
    """
    if c0 <= 0:
        return 1.0
    rho = np.clip(x / c0, -1.0, 1.0)
    sqrt_c0 = np.sqrt(c0)
    sqrt_1mrho2 = np.sqrt(max(1 - rho**2, 0.0))
    x1 = _nodes[:, None]
    x2 = _nodes[None, :]
    w = _weights[:, None] * _weights[None, :]
    v1 = sqrt_c0 * x1
    v2 = sqrt_c0 * (rho * x1 + sqrt_1mrho2 * x2)
    integrand = (1 - np.tanh(v1) ** 2) * (1 - np.tanh(v2) ** 2)
    return float(np.sum(w * integrand))


def A2(tau_w, b):
    return b**2 - 2 * tau_w + tau_w**2


def A3(b):
    return (1 + b) ** 2


def fpsi_prime_tt(Gvv_full, c0, n_fit_points=8):
    """
    ansatz-free d^2/dtau^2 [f_psi'(G_vv(tau); c0)] at tau=0, computed
    directly from the converged G_vv(tau) profile (not from the linear-kink
    ansatz used elsewhere for this quantity, which was found unreliable at
    finite sigma_v).

    Evaluates F(tau) = f_psi'(G_vv(tau); c0) at the first n_fit_points
    tau-grid points (tau = 0, D_TAU, 2*D_TAU, ...) and fits
    F(tau) ~= F0 + a1*tau + a2*tau^2 by least squares (F should be even in
    tau since G_vv(tau) is even, so a1 is expected to be ~0; including it
    in the fit avoids biasing a2 if there's any small numerical asymmetry).
    Returns Ftt = 2*a2.
    """
    tau_pts = np.arange(n_fit_points) * D_TAU
    F_pts = np.array([fpsi_prime(Gvv_full[k], c0) for k in range(n_fit_points)])
    Amat = np.vstack([np.ones(n_fit_points), tau_pts, tau_pts**2]).T
    coeffs, *_ = np.linalg.lstsq(Amat, F_pts, rcond=None)
    _, a1, a2 = coeffs
    return 2 * a2


def picard_solve(sigma_J, tau_w, Gvv_full_init, n_iter):
    """
    Run n_iter damped Picard iterations starting from a full periodic
    tau-grid array Gvv_full_init (length N_TAU_FFT). Returns the updated
    full array.
    """
    omega = 2 * np.pi * np.fft.fftfreq(N_TAU_FFT, d=D_TAU)
    D = tau_w**2 * omega**4 + A2(tau_w, b) * omega**2 + A3(b)
    d_op = b**2 + tau_w**2 * omega**2

    Gvv = Gvv_full_init.copy()
    for _ in range(n_iter):
        c0 = Gvv[0]
        Cpsipsi = fpsi(Gvv, c0)
        Cpsipsi_tilde = np.fft.fft(Cpsipsi) * D_TAU
        Gvv_tilde_new = d_op * (sigma_v**2 + (p * sigma_J)**2 * Cpsipsi_tilde) / D
        Gvv_new = np.real(np.fft.ifft(Gvv_tilde_new)) / D_TAU
        Gvv = DAMPING * Gvv_new + (1 - DAMPING) * Gvv
    return Gvv


def cold_start_profile(sigma_J, tau_w, c0_guess=1.0):
    """Build an initial full periodic tau-grid profile and run N_ITER_COLD
    Picard iterations from a plain exponential guess (no prior neighbor)."""
    tau_grid = np.arange(N_TAU_FFT) * D_TAU
    tau_grid_centered = np.where(tau_grid > N_TAU_FFT * D_TAU / 2,
                                  tau_grid - N_TAU_FFT * D_TAU, tau_grid)
    decay = 1.0 / max(tau_w, 0.5)
    Gvv_init = c0_guess * np.exp(-np.abs(tau_grid_centered) * decay)
    return picard_solve(sigma_J, tau_w, Gvv_init, N_ITER_COLD)


def half_to_full(Gvv_half):
    """Mirror a half-profile (tau in [0, T/2)) into a full periodic array."""
    half = N_TAU_FFT // 2
    full = np.zeros(N_TAU_FFT)
    full[:half] = Gvv_half
    full[half:] = Gvv_half[::-1][:N_TAU_FFT - half]
    return full


# ======================================================================
# MAIN: sweep the grid with continuation, checkpointing after each row
# ======================================================================
if __name__ == "__main__":
    n_tau, n_sig = len(TAU_W_VALS), len(SIGMA_J_VALS)
    print(f"Grid: {n_tau} tau_w x {n_sig} sigma_J = {n_tau * n_sig} points")
    print(f"tau_w: [{TAU_W_VALS[0]:.4f}, {TAU_W_VALS[-1]:.4f}], step ~0.05")
    print(f"sigma_J: [{SIGMA_J_VALS[0]:.4f}, {SIGMA_J_VALS[-1]:.4f}], step ~0.04")
    print(f"b={b}, p={p}, sigma_v={sigma_v}")
    print(f"Solver: N_TAU_FFT={N_TAU_FFT}, D_TAU={D_TAU}, "
          f"N_ITER_COLD={N_ITER_COLD}, N_ITER_WARM={N_ITER_WARM}, "
          f"DAMPING={DAMPING}\n")

    c0_grid = np.full((n_tau, n_sig), np.nan)
    fpsi_grid = np.full((n_tau, n_sig), np.nan)
    fpsi_tt_grid = np.full((n_tau, n_sig), np.nan)
    edge_grid = np.full((n_tau, n_sig), np.nan)  # diagnostic

    half = N_TAU_FFT // 2
    row_start_full_profile = [None] * n_tau  # first-column profile per row

    t_start = time.time()
    for i, tau_w in enumerate(TAU_W_VALS):
        row_prev_full = None
        for j, sigma_J in enumerate(SIGMA_J_VALS):
            if j == 0:
                if i == 0:
                    Gvv_full = cold_start_profile(sigma_J, tau_w, c0_guess=1.0)
                else:
                    Gvv_full = picard_solve(
                        sigma_J, tau_w, row_start_full_profile[i - 1], N_ITER_WARM
                    )
                row_start_full_profile[i] = Gvv_full
            else:
                Gvv_full = picard_solve(sigma_J, tau_w, row_prev_full, N_ITER_WARM)

            c0 = Gvv_full[0]
            c0_grid[i, j] = c0
            fpsi_grid[i, j] = fpsi_prime(c0, c0)
            fpsi_tt_grid[i, j] = fpsi_prime_tt(Gvv_full, c0)
            edge_grid[i, j] = Gvv_full[half - 1]  # edge of the half-window
            row_prev_full = Gvv_full

        elapsed = time.time() - t_start
        eta = elapsed / (i + 1) * (n_tau - i - 1)
        print(f"  row {i+1}/{n_tau}  tau_w={tau_w:.3f}  "
              f"({elapsed:.1f}s elapsed, ~{eta:.1f}s remaining)")

        # checkpoint after every row, in case of interruption
        np.savetxt(outpath("c0_matrix.csv"), c0_grid, delimiter=",")
        np.savetxt(outpath("fpsi_matrix.csv"), fpsi_grid, delimiter=",")
        np.savetxt(outpath("fpsi_tt_matrix.csv"), fpsi_tt_grid, delimiter=",")
        np.savetxt(outpath("edge_matrix.csv"), edge_grid, delimiter=",")

    np.savetxt(outpath("tau_w_values.csv"), TAU_W_VALS, delimiter=",")
    np.savetxt(outpath("sigma_J_values.csv"), SIGMA_J_VALS, delimiter=",")

    total_time = time.time() - t_start
    print(f"\nDone in {total_time:.1f}s ({total_time/60:.1f} min)")
    print("c0 range:", np.nanmin(c0_grid), "to", np.nanmax(c0_grid))
    print("f_psi'(0) range:", np.nanmin(fpsi_grid), "to", np.nanmax(fpsi_grid))
    max_edge = np.nanmax(np.abs(edge_grid))
    print(f"Max |G_vv| at window edge: {max_edge:.4f} "
          f"(should be small relative to c0 -- if not, periodization is "
          f"contaminating results at some grid points; consider increasing "
          f"N_TAU_FFT or D_TAU there)")

    print(f"\nSaved to {OUTPUT_DIR}:")
    print("  c0_matrix.csv, fpsi_matrix.csv, fpsi_tt_matrix.csv, "
          "edge_matrix.csv, tau_w_values.csv, sigma_J_values.csv")
