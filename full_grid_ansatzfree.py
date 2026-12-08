"""
Ansatz-free c0(sigma_J, tau_w) and f_psi'(sigma_J, tau_w), full resolution.

Solves the DMFT self-consistency for the whole correlation function
G_vv(tau) via Picard iteration in frequency space -- NOT the near-tau=0
linear-kink ansatz.

Model (g-parametrization, adaptation strength g in the v-equation):

    dv_i/dt       = -v_i - g w_i - sum_j c_ij J_ij tanh(v_j) + I_i + eta_i
    tau_w dw_i/dt =  v_i - w_i

Governing equation (Fourier space, symbol omega):

    G_vv~(omega) = d(omega) * [sigma_v**2 + p*sigma_J**2 * C_psipsi~(omega)] / D(omega)

    D(omega) = tau_w**2*omega**4 + A2(tau_w,g)*omega**2 + A3(g)
    d(omega) = 1 + tau_w**2*omega**2
    A2(tau_w,g) = 1 - 2*g*tau_w + tau_w**2
    A3(g) = (1+g)**2

with C_psipsi(tau) = <tanh(v(t)) tanh(v(s))> for jointly Gaussian v(t), v(s)
with variance c0=G_vv(0) and covariance G_vv(tau), computed exactly via 2D
Gauss-Hermite quadrature (no small-signal / quartic-tanh truncation).

Iterated to self-consistency (Picard, damped), starting from the pure
linear/noise-driven response, then continued across the grid (each point
warm-started from a converged neighbor's full G_vv(tau) profile) to make
full-resolution coverage tractable.

USAGE: just run this file (defaults below), or
    python3 full_grid_ansatzfree.py [sigma_v] [g]
Progress is printed and checkpointed to CSV
after every tau_w row, so an interrupted run still leaves usable partial
results (later rows will be NaN in that case -- check for NaNs before use).

Estimated runtime at the default grid/settings: ~1.5 hours on a normal
laptop (the tau_w range is now [0, 4], 80 rows instead of 51). Reduce N_TAU_FFT / N_ITER_COLD / N_ITER_WARM for a faster,
slightly less accurate run if needed (see SOLVER SETTINGS below); increase
them and re-validate against direct simulation if you need higher accuracy.

Outputs (saved to a subfolder g_<g>_sigmav_<sigma_v> of OUTPUT_DIR, so runs
with different parameters never overwrite each other; OUTPUT_DIR is chosen
automatically as the first writable folder, see OUTPUT DIRECTORY below):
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
    parameters.csv        -- g, p, sigma_v and solver settings of the run
"""

import numpy as np
import time
import csv
import os
import sys
import tempfile
from numpy.polynomial.hermite_e import hermegauss

# ======================================================================
# PHYSICAL PARAMETERS (defaults; override with: python3 <file> sigma_v g)
# ======================================================================
G_ADAPT = 1.25   # adaptation strength g (old b = 0.8 corresponds to g = 1/b = 1.25)
p = 1.0
sigma_v = 0.5
if __name__ == "__main__":
    if len(sys.argv) > 1:
        sigma_v = float(sys.argv[1])
    if len(sys.argv) > 2:
        G_ADAPT = float(sys.argv[2])

# ======================================================================
# OUTPUT DIRECTORY (automatic, always writable)
# ======================================================================
# Candidates are tried in order; the first folder that can actually be
# written to is used:
#   1. $SC_OUTPUT_DIR, if set
#   2. the original OneDrive folder (only on Windows)
#   3. "Self-consistent calculations" next to this script
#   4. "Self-consistent calculations" in the home folder
#   5. the current working directory
#   6. the system temp folder (e.g. /tmp, cleared on reboot -- copy results out)
# Results go to a subfolder named after g and sigma_v.
WINDOWS_DIR = r"C:\Users\AlirezaGharahi\OneDrive - University of Lethbridge\Desktop\New folder (5)\Current\Self-consistent calculations"
SUBDIR = "Self-consistent calculations"
RUN_SUBDIR = f"g_{G_ADAPT:.3f}_sigmav_{sigma_v:.3f}"


def _writable(folder):
    try:
        os.makedirs(folder, exist_ok=True)
        probe = os.path.join(folder, ".write_test")
        with open(probe, "w") as fh:
            fh.write("ok")
        os.remove(probe)
        return True
    except OSError:
        return False


def choose_output_dir():
    candidates = []
    if os.environ.get("SC_OUTPUT_DIR"):
        candidates.append(os.environ["SC_OUTPUT_DIR"])
    if os.name == "nt":
        candidates.append(WINDOWS_DIR)
    candidates += [os.path.join(os.path.dirname(os.path.abspath(__file__)), SUBDIR),
                   os.path.join(os.path.expanduser("~"), SUBDIR),
                   os.path.join(os.getcwd(), SUBDIR),
                   os.path.join(tempfile.gettempdir(), SUBDIR)]
    for cand in candidates:
        folder = os.path.join(cand, RUN_SUBDIR)
        if _writable(folder):
            return folder
        print(f"note: {folder!r} is not writable, trying the next location")
    sys.exit("No writable output folder found (the disk may be mounted read-only). "
             "Set SC_OUTPUT_DIR to a writable folder, e.g. a USB drive, and rerun.")


OUTPUT_DIR = None   # set in __main__


def outpath(filename):
    return os.path.join(OUTPUT_DIR, filename)

# ======================================================================
# GRID (matches Mathematica's Range[lower, upper, step] semantics)
# ======================================================================
def make_range(lower, upper, step):
    n = int(np.floor((upper - lower) / step + 1e-9)) + 1
    return lower + step * np.arange(n)

TAU_W_VALS = make_range(0.001, 4.0, 0.05)      # 80 points, tau_w in [0, 4] (g-parametrization)
SIGMA_J_VALS = make_range(0.001, 4.041, 0.04)  # 102 points

# ======================================================================
# SOLVER SETTINGS (validated against direct N=500 network simulation at
# sigma_J=3, tau_w=1, sigma_v=0.5, b=0.8 -- i.e. g=1.25, tau_w=1.25 in the
# present parametrization: c0 matched to within 0.24%)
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


def A2(tau_w, g):
    return 1 - 2 * g * tau_w + tau_w**2


def A3(g):
    return (1 + g) ** 2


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
    D = tau_w**2 * omega**4 + A2(tau_w, G_ADAPT) * omega**2 + A3(G_ADAPT)
    d_op = 1 + tau_w**2 * omega**2

    Gvv = Gvv_full_init.copy()
    for _ in range(n_iter):
        c0 = Gvv[0]
        Cpsipsi = fpsi(Gvv, c0)
        Cpsipsi_tilde = np.fft.fft(Cpsipsi) * D_TAU
        Gvv_tilde_new = d_op * (sigma_v**2 + p * sigma_J**2 * Cpsipsi_tilde) / D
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
    OUTPUT_DIR = choose_output_dir()
    if OUTPUT_DIR.startswith(os.path.join(tempfile.gettempdir(), SUBDIR)):
        print("WARNING: writing to the temp folder; copy the results elsewhere before rebooting.")
    print(f"writing results to {OUTPUT_DIR}")

    def save_matrix(name, arr):
        """Write one CSV; if the write fails (e.g. the disk turns read-only
        mid-run), switch to the temp folder instead of crashing."""
        global OUTPUT_DIR
        try:
            np.savetxt(outpath(name), arr, delimiter=",")
        except OSError as e:
            OUTPUT_DIR = os.path.join(tempfile.gettempdir(), SUBDIR, RUN_SUBDIR)
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            print(f"WARNING: could not write {name} ({e}); switching to {OUTPUT_DIR}")
            np.savetxt(outpath(name), arr, delimiter=",")

    n_tau, n_sig = len(TAU_W_VALS), len(SIGMA_J_VALS)
    print(f"Grid: {n_tau} tau_w x {n_sig} sigma_J = {n_tau * n_sig} points")
    print(f"tau_w: [{TAU_W_VALS[0]:.4f}, {TAU_W_VALS[-1]:.4f}], step ~0.05")
    # axes and parameters first, so partial results are always interpretable
    save_matrix("tau_w_values.csv", TAU_W_VALS)
    save_matrix("sigma_J_values.csv", SIGMA_J_VALS)
    with open(outpath("parameters.csv"), "w") as fh:
        fh.write("name,value\n")
        for k, v in [("g", G_ADAPT), ("p", p), ("sigma_v", sigma_v), ("N_TAU_FFT", N_TAU_FFT),
                     ("D_TAU", D_TAU), ("N_ITER_COLD", N_ITER_COLD), ("N_ITER_WARM", N_ITER_WARM),
                     ("DAMPING", DAMPING), ("N_HERMITE", N_HERMITE)]:
            fh.write(f"{k},{v}\n")
    print(f"sigma_J: [{SIGMA_J_VALS[0]:.4f}, {SIGMA_J_VALS[-1]:.4f}], step ~0.04")
    print(f"g={G_ADAPT}, p={p}, sigma_v={sigma_v}")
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
        save_matrix("c0_matrix.csv", c0_grid)
        save_matrix("fpsi_matrix.csv", fpsi_grid)
        save_matrix("fpsi_tt_matrix.csv", fpsi_tt_grid)
        save_matrix("edge_matrix.csv", edge_grid)

    save_matrix("tau_w_values.csv", TAU_W_VALS)
    save_matrix("sigma_J_values.csv", SIGMA_J_VALS)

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
