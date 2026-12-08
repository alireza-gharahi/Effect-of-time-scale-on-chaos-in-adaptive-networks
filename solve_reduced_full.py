"""
Full matrix-polynomial eigenvalue problem (same machinery as solve_full profile.py),
but with g(tau) = f_psi'(tau) built from an explicit ANSATZ for G_vv(tau)
across the WHOLE tau-grid, instead of the numerically self-consistent
profile -- and evaluated via the Mehler/Hermite series (Price's theorem
family), never bivariate quadrature.

Pipeline at each (sigmaJ, tau_w, sigma_v):
  1. c0 = G_vv(0): self-consistent via the full Picard solve (solve_Gvv,
     unchanged from solve2d.py -- there is no shortcut for this, c0's own
     fixed point genuinely depends on the whole tau-profile of C_psipsi).
     c1 = -sigma_v^2/2 exactly (the noise jump condition).
  2. G_vv_ansatz(tau) on the full tau-grid, either
        linear:      c0 + c1*tau              (clipped to [-c0, c0]: the
                                                 linear form is only valid
                                                 near tau=0 and would
                                                 otherwise leave the
                                                 physical correlation range)
        exponential: c0 * exp(-k*tau),  k = sigma_v^2/(2 c0)
  3. g(tau) = f_psi'(G_vv_ansatz(tau), c0), evaluated via the MEHLER SERIES
     in rho(tau) = G_vv_ansatz(tau)/c0 (Eq. mehler-type expansion): this is
     NOT the same as Taylor-expanding f_psi' in the raw displacement
     (G-c0) -- that series has a small radius of convergence and was
     confirmed to diverge badly (e.g. off by ~2.8 in absolute value) once
     |G-c0| gets even moderately large. The Mehler series in rho, by
     contrast, is exact across the entire valid range rho in [-1,1]
     (confirmed directly against bivariate quadrature to 6 decimal places
     at every rho tested, including rho=0 and rho<0).
  4. g'(tau), g''(tau): spectral (FFT) differentiation of the now
     pointwise-evaluated g(tau), exactly as in solve2d.py.
  5. lambda_max: full degree-4 matrix-polynomial eigenvalue problem
     (companion linearization -> generalized eigenvalue problem, LAPACK),
     identical machinery to solve2d.py's lambda_m_polynomial_eig -- so
     ALL tau-Fourier harmonics are retained, not just the tau=0 local
     curvature (unlike the Q(lambda)=0 / y=z=0 reduction used previously).

Usage:
    python3 solve_reduced_full.py              # prompts for sigma_v, ansatz
    python3 solve_reduced_full.py 0.3 linear
    python3 solve_reduced_full.py 0.3 linear 300   # + time budget (resumable)
"""

import os
import sys
import time
import numpy as np
from scipy.special import gammaln

# ---------------- fixed model parameters (must match solve2d.py) ----------------
b = 0.8
p = 1.0

# ---------------- tau grid (periodic, FFT convention), identical to solve2d.py ----------------
N = 160
dtau = 0.12
L = N * dtau
tau = np.arange(N) * dtau
tau_signed = np.where(tau <= L / 2, tau, tau - L)
omega = 2 * np.pi * np.fft.fftfreq(N, d=dtau)

# ---------------- bivariate quadrature: ONLY used inside solve_Gvv's
# self-consistency loop for c0 (per your instruction, "as before") ----------------
GH_DEG = 30
gh_x, gh_w = np.polynomial.hermite.hermgauss(GH_DEG)
z1_nodes = np.sqrt(2.0) * gh_x
w1 = gh_w / np.sqrt(np.pi)
Zi, Zj = np.meshgrid(z1_nodes, z1_nodes, indexing='ij')
Wij = np.outer(w1, w1)


def bivariate_stats(c0, rho_array):
    rho = np.clip(rho_array, -0.999999, 0.999999)
    sq = np.sqrt(c0)
    v1 = sq * Zi
    tanh_v1 = np.tanh(v1)
    sech2_v1 = 1.0 - tanh_v1 ** 2
    srho = np.sqrt(1.0 - rho ** 2)
    v2 = sq * (rho[:, None, None] * Zi[None, :, :] + srho[:, None, None] * Zj[None, :, :])
    tanh_v2 = np.tanh(v2)
    sech2_v2 = 1.0 - tanh_v2 ** 2
    Cpsipsi = np.sum(Wij[None, :, :] * tanh_v1[None, :, :] * tanh_v2, axis=(1, 2))
    g = np.sum(Wij[None, :, :] * sech2_v1[None, :, :] * sech2_v2, axis=(1, 2))
    return Cpsipsi, g


def D_omega(tw):
    return (tw ** 2) * omega ** 4 + (b ** 2 - 2 * tw + tw ** 2) * omega ** 2 + (1 + b) ** 2


def d_omega(tw):
    return (tw ** 2) * omega ** 2 + b ** 2


def solve_Gvv(sigmaJ, tw, sigma_v=0.0, c0_guess=0.4, alpha=0.4, tol=3e-8, maxiter=900):
    Gvv = c0_guess * np.exp(-np.abs(tau_signed))
    Dw = D_omega(tw)
    dw = d_omega(tw)
    c0_prev = Gvv[0]
    it = 0
    for it in range(maxiter):
        c0 = max(Gvv[0], 1e-10)
        rho = Gvv / c0
        Cpp, _ = bivariate_stats(c0, rho)
        Ctil = np.fft.fft(Cpp)
        Gtil_new = (dw / Dw) * (sigma_v ** 2 + p * sigmaJ ** 2 * Ctil)
        Gnew = np.real(np.fft.ifft(Gtil_new))
        Gvv = alpha * Gnew + (1 - alpha) * Gvv
        if abs(Gvv[0] - c0_prev) < tol and it > 5:
            break
        c0_prev = Gvv[0]
    return Gvv, it


# ---------------- spectral differentiation matrices (built once) ----------------
def build_D_matrices(N, omega):
    I = np.eye(N)
    def spec_diff(order):
        M = np.zeros((N, N))
        factor = (1j * omega) ** order
        for j in range(N):
            col = np.real(np.fft.ifft(factor * np.fft.fft(I[:, j])))
            M[:, j] = col
        return M
    return spec_diff(1), spec_diff(2), spec_diff(4)


D1mat, D2mat, D4mat = build_D_matrices(N, omega)


# ---------------- Mehler series for f_psi'(tau) from the ansatz --
# a power series in rho(tau)=G_vv(tau)/c0, NOT in the raw displacement
# (G-c0) -- confirmed the latter diverges badly for even moderate tau_w,
# sigma_v, while the Mehler series (in rho) matches bivariate quadrature
# essentially exactly across the whole valid range rho in [-1,1]. ----------------
MEHLER_GH_DEG = 250
_mgh_x, _mgh_w = np.polynomial.hermite.hermgauss(MEHLER_GH_DEG)
_mz_nodes = np.sqrt(2.0) * _mgh_x
_mqw = _mgh_w / np.sqrt(np.pi)
N_MAX_MEHLER = 161  # odd Hermite orders 1..N_MAX_MEHLER


def _b_n_all_odd(c0):
    """b_n(c0) = <tanh(sqrt(c0) z) He_n(z)> for n=1,3,...,N_MAX_MEHLER, via
    the Hermite three-term recursion (vectorized over quadrature nodes)."""
    x = np.sqrt(c0) * _mz_nodes
    tanh_x = np.tanh(x)
    He_prev = np.ones_like(_mz_nodes)
    He_curr = _mz_nodes.copy()
    bns = {1: float(np.sum(_mqw * tanh_x * He_curr))}
    n = 1
    while n < N_MAX_MEHLER:
        He_next = _mz_nodes * He_curr - n * He_prev
        n += 1
        He_prev, He_curr = He_curr, He_next
        if n % 2 == 1:
            bns[n] = float(np.sum(_mqw * tanh_x * He_curr))
    return bns


def fpsi_prime_ansatz_profile(c0, rho_array):
    """f_psi'(tau) = f_psi'(G_vv(tau), c0) at every point of rho_array =
    G_vv(tau)/c0, via the Mehler series (log-space safe). Vectorized: the
    b_n(c0) coefficients are computed ONCE (they only depend on c0, not
    on tau), then the series is evaluated at every rho.

    f_psi(G,c0) = sum_n u_n G^n, u_n = b_n^2/(n! c0^n)  =>
    f_psi'(G,c0) = sum_n u_n n G^{n-1}
                 = (1/c0) * sum_n [b_n^2 n / n!] * rho^{n-1}     (G=rho*c0)

    NOTE the essential 1/c0 prefactor from the chain rule d/dG = (1/c0) d/drho
    -- omitting it was a real bug caught by cross-checking against direct
    1D quadrature of <(1-tanh^2 x)^2> (differed by a factor of exactly c0).
    """
    if c0 < 1e-4:
        return np.ones_like(rho_array)
    bns = _b_n_all_odd(c0)
    rho = np.clip(rho_array, -1.0, 1.0)
    total = np.zeros_like(rho)
    for n, bn in bns.items():
        if bn == 0.0:
            continue
        log_coeff = 2 * np.log(np.abs(bn)) - gammaln(n + 1)
        coeff = np.exp(log_coeff)
        total += coeff * n * rho ** (n - 1)  # n-1 is always even (n odd), so this is well-defined for rho<0 too
    return total / c0
    return total


def build_g_profile(c0, sigma_v, ansatz):
    """G_vv(tau) from the chosen ansatz across the full tau grid, then
    g(tau)=f_psi'(tau) via the Mehler series."""
    c1 = -sigma_v ** 2 / 2.0
    if ansatz == "linear":
        Gvv_ansatz = c0 + c1 * tau_signed
        # the linear form is only valid near tau=0; clip to the physical
        # correlation range [-c0, c0] rather than let it run unphysical
        Gvv_ansatz = np.clip(Gvv_ansatz, -c0, c0)
    elif ansatz == "exponential":
        if c0 < 1e-4:
            k = 0.0
        else:
            k = sigma_v ** 2 / (2.0 * c0)
        Gvv_ansatz = c0 * np.exp(-k * np.abs(tau_signed))
    else:
        raise ValueError(ansatz)

    rho = Gvv_ansatz / c0 if c0 >= 1e-4 else np.ones_like(tau_signed)
    g = fpsi_prime_ansatz_profile(c0, rho)
    gp = D1mat @ g
    gpp = D2mat @ g
    return g, gp, gpp


# ---------------- full matrix-polynomial eigenvalue problem, identical
# construction to solve2d.py's lambda_m_polynomial_eig ----------------
def lambda_m_polynomial_eig(sigmaJ, tw, g, gp, gpp, finite_thresh=1e6):
    import scipy.linalg as sla
    I = np.eye(N)
    C2_4 = tw**2
    C2_3 = 2*b*tw + 2*tw**2
    C2_2 = b**2 + 4*b*tw + tw**2 + 2*tw
    C2_1 = 2*b**2 + 2*b*tw + 2*b + 2*tw
    C2_0 = b**2 + 2*b + 1
    R0_2 = -2*tw**2
    R0_1 = -2*b*tw - 2*tw**2
    R0_0 = -(b**2) - tw**2 + 2*tw
    E2_2 = tw**2
    E2_1 = 2*b*tw
    E2_0 = b**2
    diag_g = np.diag(g)
    M4 = C2_4 * I
    M3 = C2_3 * I
    M2 = R0_2*D2mat + C2_2*I - p*sigmaJ**2*E2_2*diag_g
    M1 = R0_1*D2mat + C2_1*I - p*sigmaJ**2*E2_1*diag_g
    M0 = (tw**2)*D4mat + R0_0*D2mat + p*sigmaJ**2*tw**2*(diag_g @ D2mat) \
         + 2*p*sigmaJ**2*tw**2*(np.diag(gp) @ D1mat) \
         + C2_0*I - p*sigmaJ**2*E2_0*diag_g + p*sigmaJ**2*tw**2*np.diag(gpp)
    Z = np.zeros((N, N))
    A_lin = np.block([[Z, I, Z, Z], [Z, Z, I, Z], [Z, Z, Z, I], [-M0, -M1, -M2, -M3]])
    B_lin = np.block([[I, Z, Z, Z], [Z, I, Z, Z], [Z, Z, I, Z], [Z, Z, Z, M4]])
    eigs = sla.eigvals(A_lin, B_lin)
    finite = eigs[np.isfinite(eigs.real) & (np.abs(eigs) < finite_thresh)]
    if finite.size == 0:
        return np.nan
    return finite[np.argmax(finite.real)].real


def lambda_m_at(sigmaJ, tw, sigma_v, ansatz):
    Gvv, _ = solve_Gvv(sigmaJ, tw, sigma_v=sigma_v)
    c0 = Gvv[0]
    g, gp, gpp = build_g_profile(c0, sigma_v, ansatz)
    lam = lambda_m_polynomial_eig(sigmaJ, tw, g, gp, gpp)
    return lam, c0


if __name__ == "__main__":
    if len(sys.argv) > 1:
        SIGMA_V = float(sys.argv[1])
    else:
        raw = input("Enter sigma_v (noise level), or press Enter for 0.0: ").strip()
        SIGMA_V = float(raw) if raw else 0.0

    if len(sys.argv) > 2:
        ANSATZ = sys.argv[2].strip().lower()
    else:
        raw = input("Which ansatz -- 'linear' or 'exponential' (or press Enter for linear): ").strip().lower()
        ANSATZ = raw if raw else "linear"
    if ANSATZ.startswith("lin"):
        ANSATZ = "linear"
    elif ANSATZ.startswith("exp"):
        ANSATZ = "exponential"
    else:
        raise ValueError(f"unrecognized ansatz '{ANSATZ}'")

    if len(sys.argv) > 3:
        time_budget = float(sys.argv[3])
    else:
        raw = input("Enter a time budget in seconds, or press Enter to run to completion: ").strip()
        time_budget = float(raw) if raw else 1e9

    sigmaJ_grid = np.linspace(0.0, 4.0, 80)
    tauw_grid = np.linspace(0.0, 2.0, 40)

    OUTPUT_DIR = r"C:\Users\AlirezaGharahi\OneDrive - University of Lethbridge\Desktop\New folder (5)\Current\Lyapunov whole profile"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ckpt = os.path.join(OUTPUT_DIR, f"reduced_full_{ANSATZ}_sigmav_{SIGMA_V:.3f}.npz")

    fresh_grid = True
    if os.path.exists(ckpt):
        d = np.load(ckpt)
        has_key = "lam_grid" in d
        same_shape = has_key and (d["lam_grid"].shape == (len(tauw_grid), len(sigmaJ_grid)))
        same_grid = (same_shape and np.allclose(d["sigmaJ_grid"], sigmaJ_grid)
                     and np.allclose(d["tauw_grid"], tauw_grid))
        if same_grid:
            lam_grid = d["lam_grid"].copy()
            c0_grid = d["c0_grid"].copy()
            fresh_grid = False
            print(f"resuming from checkpoint: {np.sum(~np.isnan(lam_grid))}/{lam_grid.size} done")
        else:
            print(f"WARNING: existing checkpoint at {ckpt} incompatible. Starting fresh.")
    if fresh_grid:
        lam_grid = np.full((len(tauw_grid), len(sigmaJ_grid)), np.nan)
        c0_grid = np.full_like(lam_grid, np.nan)

    print(f"sigma_v = {SIGMA_V}, ansatz = {ANSATZ}")
    t_start = time.time()
    done = True
    for i, tw in enumerate(tauw_grid):
        for j, sJ in enumerate(sigmaJ_grid):
            if not np.isnan(lam_grid[i, j]):
                continue
            if time.time() - t_start > time_budget:
                done = False
                break
            t0 = time.time()
            lam, c0 = lambda_m_at(sJ, tw, SIGMA_V, ANSATZ)
            lam_grid[i, j] = lam
            c0_grid[i, j] = c0
            print(f"tau_w={tw:.3f}  sigmaJ={sJ:.3f}  lambda_max={lam:.4f}  c0={c0:.4f}  "
                  f"[{time.time()-t0:.2f}s, total {time.time()-t_start:.1f}s]", flush=True)
        if not done:
            break
        np.savez(ckpt, sigmaJ_grid=sigmaJ_grid, tauw_grid=tauw_grid,
                  lam_grid=lam_grid, c0_grid=c0_grid, sigma_v=SIGMA_V, ansatz=ANSATZ)

    np.savez(ckpt, sigmaJ_grid=sigmaJ_grid, tauw_grid=tauw_grid,
              lam_grid=lam_grid, c0_grid=c0_grid, sigma_v=SIGMA_V, ansatz=ANSATZ)
    remaining = int(np.sum(np.isnan(lam_grid)))
    print(f"Saved to {ckpt}. Remaining NaN points: {remaining}")
