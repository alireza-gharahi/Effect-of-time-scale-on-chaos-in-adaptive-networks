"""
Full matrix-polynomial eigenvalue problem, with BOTH c0 and the eigenvalue
profile F(tau)=f_psi'(tau) derived from an explicit ANSATZ for G_vv(tau) --
zero bivariate quadrature anywhere in this file.

Model (g-parametrization, adaptation strength g in the v-equation):

    dv_i/dt       = -v_i - g w_i - sum_j c_ij J_ij tanh(v_j) + I_i + eta_i
    tau_w dw_i/dt =  v_i - w_i

(Equivalent to the old b-model with g = 1/b, tau_w = tau_w_old / b.)
The profile f_psi'(tau) is called F here (not g), since g is the adaptation
strength.

Pipeline at each (sigmaJ, tau_w, sigma_v):

  1. c1 = -sigma_v^2/2 exactly (the noise jump condition).

  2. c0: SELF-CONSISTENT via the ansatz, not the spectral/Picard solve.
     Build G_vv_ansatz(tau) (linear or exponential, parametrized by a
     TRIAL c0), evaluate f_psi(G_vv_ansatz(tau); c0) via the Mehler series
     (Price's theorem family, log-space safe -- never bivariate
     quadrature), and solve

         c0 = sigma_v^2 K0 + p sigmaJ^2 int_{-inf}^{inf} K(tau)
                                          f_psi(G_vv_ansatz(tau); c0) dtau

     for c0 by root-finding. K(tau) is the EXACT closed-form kernel
     (inverse Fourier transform of d(omega)/D(omega)), obtained via
     residues at the roots of tau_w^2 kappa^4 - A2 kappa^2 + A3 = 0:

         K(tau) = sum_{i=1,2} A_i exp(-kappa_i |tau|),
         A_i = (1 - tau_w^2 kappa_i^2) / (2 tau_w^2 kappa_i (kappa_j^2 - kappa_i^2)),
         A2 = 1 - 2 g tau_w + tau_w^2,  A3 = (1+g)^2

     (validated directly against a finely-resolved numerical inverse FFT
     of d(omega)/D(omega), agreeing to the residual truncation error of
     the numerical check). The tau_w=0 case is degenerate (the quartic
     drops to a single root) and uses the closed form K(tau)=e^{-beta|tau|}/(2 beta),
     beta = 1 + g.

  3. Once c0 is found, F(tau) = f_psi'(G_vv_ansatz(tau); c0) via the SAME
     Mehler-series machinery (now the derivative series, with the
     essential 1/c0 chain-rule factor -- an earlier version of this file
     omitted it, confirmed as a real bug giving values off by exactly a
     factor of c0).

  4. F'(tau), F''(tau): spectral (FFT) differentiation of the pointwise
     F(tau) array, as in solve2d.py.

  5. lambda_max: full degree-4 matrix-polynomial eigenvalue problem
     (companion linearization -> generalized eigenvalue problem, LAPACK) --
     identical machinery to solve2d.py, retaining all tau-Fourier
     harmonics, not just the tau=0 local curvature.

Usage:
    python3 solve_reduced_c0ansatz.py                    # prompts for sigma_v, ansatz, budget, g
    python3 solve_reduced_c0ansatz.py 0.3 linear
    python3 solve_reduced_c0ansatz.py 0.3 linear 300      # + time budget (resumable)
    python3 solve_reduced_c0ansatz.py 0.3 linear 300 1.25 # + adaptation strength g
"""

import os
import sys
import time
import numpy as np
import scipy.linalg as sla
from scipy.special import gammaln
from scipy.optimize import brentq

# ---------------- fixed model parameters ----------------
G_ADAPT = 1.25   # adaptation strength g (default; can be overridden at the prompt / argv)
p = 1.0

# ---------------- tau grid (periodic, FFT convention) ----------------
N = 160
dtau = 0.12
L = N * dtau
tau = np.arange(N) * dtau
tau_signed = np.where(tau <= L / 2, tau, tau - L)
omega = 2 * np.pi * np.fft.fftfreq(N, d=dtau)


def D_omega(tw):
    """|P(i omega)|^2 with P(s) = (s+1)(tau_w s+1) + g."""
    return (tw ** 2) * omega ** 4 + (1 - 2 * G_ADAPT * tw + tw ** 2) * omega ** 2 + (1 + G_ADAPT) ** 2


def d_omega(tw):
    """|B(i omega)|^2 with B(s) = tau_w s + 1."""
    return (tw ** 2) * omega ** 2 + 1.0


# ---------------- exact closed-form kernel K(tau) = F^-1[d(omega)/D(omega)] ----------------
def kernel_K(tw, tau_array=None):
    """K(tau) via residues at the roots of tau_w^2 kappa^4 - A2 kappa^2 + A3 = 0
    (validated against a finely-resolved numerical inverse FFT of d(omega)/D(omega))."""
    if tau_array is None:
        tau_array = tau_signed
    A2 = 1 - 2 * G_ADAPT * tw + tw ** 2
    A3 = (1 + G_ADAPT) ** 2
    if tw < 1e-9:
        beta = 1 + G_ADAPT
        return np.exp(-beta * np.abs(tau_array)) / (2 * beta)
    coeffs = [tw ** 2, -A2, A3]
    x_roots = np.roots(coeffs)  # x = kappa^2
    kappas = np.sqrt(x_roots.astype(complex))
    kappas = np.array([k if k.real > 0 else -k for k in kappas])
    k1, k2 = kappas
    A1 = (1 - tw ** 2 * k1 ** 2) / (2 * tw ** 2 * k1 * (k2 ** 2 - k1 ** 2))
    A2c = (1 - tw ** 2 * k2 ** 2) / (2 * tw ** 2 * k2 * (k1 ** 2 - k2 ** 2))
    K = A1 * np.exp(-k1 * np.abs(tau_array)) + A2c * np.exp(-k2 * np.abs(tau_array))
    return np.real(K)


# ---------------- Mehler/Hermite series machinery (Price's theorem family) ----------------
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


def fpsi_value_profile(c0, rho_array):
    """f_psi(G,c0) = sum_n u_n G^n = sum_n [b_n(c0)^2/n!] rho^n  (Mehler series,
    the VALUE, not the derivative -- needed for the c0 self-consistency
    integral). Log-space safe."""
    if c0 < 1e-4:
        return np.zeros_like(rho_array)
    bns = _b_n_all_odd(c0)
    rho = np.clip(rho_array, -1.0, 1.0)
    total = np.zeros_like(rho)
    for n, bn in bns.items():
        if bn == 0.0:
            continue
        log_coeff = 2 * np.log(np.abs(bn)) - gammaln(n + 1)
        coeff = np.exp(log_coeff)
        total += coeff * rho ** n
    return total


def fpsi_prime_profile(c0, rho_array):
    """f_psi'(G,c0) = d/dG f_psi = (1/c0) sum_n [b_n(c0)^2 n/n!] rho^{n-1}
    (Mehler series, the DERIVATIVE -- needed for the eigenvalue problem).
    Essential 1/c0 chain-rule factor included (an earlier version of this
    file omitted it -- confirmed as a real bug, off by exactly a factor
    of c0)."""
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
        total += coeff * n * rho ** (n - 1)
    return total / c0


# ---------------- ansatz for G_vv(tau) ----------------
def Gvv_ansatz_profile(c0, sigma_v, ansatz, tau_array=None):
    if tau_array is None:
        tau_array = tau_signed
    c1 = -sigma_v ** 2 / 2.0
    if ansatz == "linear":
        # G_vv is even in tau: use |tau| (the signed tau made the profile flat
        # for tau < 0 after clipping).
        Gvv = c0 + c1 * np.abs(tau_array)
        Gvv = np.clip(Gvv, -c0, c0)
    elif ansatz == "exponential":
        k = sigma_v ** 2 / (2.0 * c0) if c0 >= 1e-4 else 0.0
        Gvv = c0 * np.exp(-k * np.abs(tau_array))
    else:
        raise ValueError(ansatz)
    return Gvv


# ---------------- c0 self-consistency via the ansatz + kernel integral ----------------
def solve_c0_ansatz(sigmaJ, tw, sigma_v, ansatz):
    """c0 = sigma_v^2 K0 + p sigmaJ^2 int K(tau) f_psi(G_vv_ansatz(tau);c0) dtau,
    solved by root-finding. The integral is evaluated on the standard
    tau-grid (K(tau) decays exponentially, so this periodic-domain
    Riemann sum is an adequate approximation to the true -inf..inf
    integral for the domain size used, L=19.2).

    The residual is NOT monotonic in c0 (confirmed directly: e.g. at
    sigmaJ=4, tau_w=0, sigma_v=0 it is positive near c0=0, dips negative
    around c0~0.5-1, then rises positive again past c0~1.5) -- a naive
    two-endpoint bracket check misses this. Scan a sequence of c0 values,
    collect every sign change, and take the LARGEST root (the physical,
    stable nontrivial branch)."""
    K = kernel_K(tw)
    K0 = K[0]

    def residual(c0):
        if c0 < 1e-10:
            fpsi_vals = np.zeros(N)
        else:
            Gvv = Gvv_ansatz_profile(c0, sigma_v, ansatz)
            rho = Gvv / c0
            fpsi_vals = fpsi_value_profile(c0, rho)
        integral = dtau * np.sum(K * fpsi_vals)
        return c0 - (sigma_v ** 2 * K0 + p * sigmaJ ** 2 * integral)

    # Upper end of the scan: since |f_psi| <= 1, any root obeys
    # c0 <= sigma_v^2 K0 + p sigmaJ^2 int |K| dtau, for either ansatz.
    c0_max = sigma_v ** 2 * K0 + p * sigmaJ ** 2 * dtau * np.sum(np.abs(K)) + 1e-3
    c0_scan = np.linspace(1e-6, max(c0_max, 1e-3), 400)
    r_scan = np.array([residual(c) for c in c0_scan])
    signs = np.sign(r_scan)
    best_root = None
    for i in range(len(c0_scan) - 1):
        if signs[i] != signs[i + 1] and signs[i] != 0 and signs[i + 1] != 0:
            root = brentq(residual, c0_scan[i], c0_scan[i + 1], xtol=1e-10)
            if best_root is None or root > best_root:
                best_root = root
    return best_root if best_root is not None else 0.0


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


def build_F_profile(c0, sigma_v, ansatz):
    """F(tau) = f_psi'(G_vv_ansatz(tau); c0) and its first two tau-derivatives."""
    Gvv = Gvv_ansatz_profile(c0, sigma_v, ansatz)
    rho = Gvv / c0 if c0 >= 1e-4 else np.ones(N)
    F = fpsi_prime_profile(c0, rho)
    Fp = D1mat @ F
    Fpp = D2mat @ F
    return F, Fp, Fpp


# ---------------- full matrix-polynomial eigenvalue problem (as in solve2d.py) ----------------
def lambda_m_polynomial_eig(sigmaJ, tw, F, Fp, Fpp, finite_thresh=1e6):
    """Companion linearization of the degree-4 matrix polynomial, with
       a(lam)  = tw lam^2 + (1+tw) lam + (1+g),
       h(lam)  = 2 tw lam + 1 + tw,  R0 = 2 tw a - h^2,
       B(lam)  = tw lam + 1."""
    I = np.eye(N)
    gA = G_ADAPT
    # a(lam)^2 coeffs (lam^4..0)
    C2_4 = tw**2
    C2_3 = 2*tw*(1 + tw)
    C2_2 = (1 + tw)**2 + 2*tw*(1 + gA)
    C2_1 = 2*(1 + tw)*(1 + gA)
    C2_0 = (1 + gA)**2
    # R0(lam) coeffs (lam^2..0); R0_0 = -A2
    R0_2 = -2*tw**2
    R0_1 = -2*tw*(1 + tw)
    R0_0 = -(1 - 2*gA*tw + tw**2)
    # B(lam)^2 = (tw lam + 1)^2 coeffs (lam^2..0)
    E2_2 = tw**2
    E2_1 = 2*tw
    E2_0 = 1.0
    diag_g = np.diag(F)
    M4 = C2_4 * I
    M3 = C2_3 * I
    M2 = R0_2*D2mat + C2_2*I - p*sigmaJ**2*E2_2*diag_g
    M1 = R0_1*D2mat + C2_1*I - p*sigmaJ**2*E2_1*diag_g
    M0 = (tw**2)*D4mat + R0_0*D2mat + p*sigmaJ**2*tw**2*(diag_g @ D2mat) \
         + 2*p*sigmaJ**2*tw**2*(np.diag(Fp) @ D1mat) \
         + C2_0*I - p*sigmaJ**2*E2_0*diag_g + p*sigmaJ**2*tw**2*np.diag(Fpp)
    Z = np.zeros((N, N))
    A_lin = np.block([[Z, I, Z, Z], [Z, Z, I, Z], [Z, Z, Z, I], [-M0, -M1, -M2, -M3]])
    B_lin = np.block([[I, Z, Z, Z], [Z, I, Z, Z], [Z, Z, I, Z], [Z, Z, Z, M4]])
    eigs = sla.eigvals(A_lin, B_lin)
    finite = eigs[np.isfinite(eigs.real) & (np.abs(eigs) < finite_thresh)]
    if finite.size == 0:
        return np.nan
    return finite[np.argmax(finite.real)].real


def lambda_m_at(sigmaJ, tw, sigma_v, ansatz):
    c0 = solve_c0_ansatz(sigmaJ, tw, sigma_v, ansatz)
    F, Fp, Fpp = build_F_profile(c0, sigma_v, ansatz)
    lam = lambda_m_polynomial_eig(sigmaJ, tw, F, Fp, Fpp)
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

    if len(sys.argv) > 4:
        G_ADAPT = float(sys.argv[4])
    else:
        raw = input(f"Enter adaptation strength g, or press Enter for {G_ADAPT}: ").strip()
        G_ADAPT = float(raw) if raw else G_ADAPT

    sigmaJ_grid = np.linspace(0.0, 4.0, 80)
    tauw_grid = np.linspace(0.0, 4.0, 80)    # new tau_w range, same spacing (~0.05) as before

    # ---------------- output directory (automatic, always writable) ----------------
    # Candidates are tried in order; the first folder that can actually be
    # written to is used, so the run never dies at the first checkpoint:
    #   1. $LYAP_OUTPUT_DIR, if set
    #   2. the original OneDrive folder (only on Windows)
    #   3. "Lyapunov whole profile" next to this script
    #   4. "Lyapunov whole profile" in the home folder
    #   5. the current working directory
    #   6. the system temp folder (e.g. /tmp, cleared on reboot -- copy results out)
    import tempfile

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

    WINDOWS_DIR = r"C:\Users\AlirezaGharahi\OneDrive - University of Lethbridge\Desktop\New folder (5)\Current\Lyapunov whole profile"
    SUBDIR = "Lyapunov whole profile"
    candidates = []
    if os.environ.get("LYAP_OUTPUT_DIR"):
        candidates.append(os.environ["LYAP_OUTPUT_DIR"])
    if os.name == "nt":
        candidates.append(WINDOWS_DIR)
    candidates += [os.path.join(os.path.dirname(os.path.abspath(__file__)), SUBDIR),
                   os.path.join(os.path.expanduser("~"), SUBDIR),
                   os.path.join(os.getcwd(), SUBDIR),
                   os.path.join(tempfile.gettempdir(), SUBDIR)]

    OUTPUT_DIR = None
    for cand in candidates:
        if _writable(cand):
            OUTPUT_DIR = cand
            break
        print(f"note: {cand!r} is not writable, trying the next location")
    if OUTPUT_DIR is None:
        sys.exit("No writable output folder found (the disk may be mounted read-only). "
                 "Set LYAP_OUTPUT_DIR to a writable folder, e.g. a USB drive, and rerun.")
    if OUTPUT_DIR == os.path.join(tempfile.gettempdir(), SUBDIR):
        print("WARNING: writing to the temp folder; copy the results elsewhere before rebooting.")
    print(f"writing results to {OUTPUT_DIR}")
    # Ansatz, noise level and g are all in the filename.
    ckpt = os.path.join(OUTPUT_DIR, f"reduced_c0ansatz_{ANSATZ}_sigmav_{SIGMA_V:.3f}_g_{G_ADAPT:.3f}.npz")

    fresh_grid = True
    if os.path.exists(ckpt):
        d = np.load(ckpt)
        has_key = "lam_grid" in d
        same_shape = has_key and (d["lam_grid"].shape == (len(tauw_grid), len(sigmaJ_grid)))
        same_grid = (same_shape and np.allclose(d["sigmaJ_grid"], sigmaJ_grid)
                     and np.allclose(d["tauw_grid"], tauw_grid)
                     and "g" in d.files and np.isclose(float(d["g"]), G_ADAPT))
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

    def save_checkpoint():
        """Save the grid; if the write fails (e.g. the disk turns read-only
        mid-run), fall back to the temp folder instead of crashing."""
        global ckpt
        data = dict(sigmaJ_grid=sigmaJ_grid, tauw_grid=tauw_grid, lam_grid=lam_grid,
                    c0_grid=c0_grid, sigma_v=SIGMA_V, ansatz=ANSATZ, g=G_ADAPT, p=p)
        try:
            np.savez(ckpt, **data)
        except OSError as e:
            fallback = os.path.join(tempfile.gettempdir(), os.path.basename(ckpt))
            print(f"WARNING: could not write {ckpt} ({e}); saving to {fallback} instead")
            np.savez(fallback, **data)
            ckpt = fallback

    print(f"sigma_v = {SIGMA_V}, ansatz = {ANSATZ}, g = {G_ADAPT}")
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
        save_checkpoint()  # checkpoint after each row

    save_checkpoint()
    remaining = int(np.sum(np.isnan(lam_grid)))
    print(f"Saved to {ckpt}. Remaining NaN points: {remaining}")
