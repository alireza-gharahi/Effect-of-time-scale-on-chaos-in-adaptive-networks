"""
Full tau-profile solution of the maximum Lyapunov exponent for the
two-time-scale network (Eq. 1 of the manuscript), on a 2D grid of
(tau_w, sigma_J), with an optional noise level sigma_v.

Model (g-parametrization: adaptation strength g in the v-equation):

    dv_i/dt       = -v_i - g w_i - sum_j c_ij J_ij tanh(v_j) + I_i + eta_i
    tau_w dw_i/dt =  v_i - w_i

(Equivalent to the old b-model via w_old = g w, with g = 1/b and
tau_w = tau_w_old / b.)

Method (no small-tau / constant-mode approximation anywhere):
  1. Solve the DMFT self-consistency for G_vv(tau) by damped Picard
     iteration in Fourier space, with C_psipsi(tau) evaluated by EXACT
     bivariate Gauss-Hermite quadrature (not a Taylor truncation of tanh).
       D(omega) = tau_w^2 omega^4 + (1 - 2 g tau_w + tau_w^2) omega^2 + (1+g)^2
       d(omega) = 1 + tau_w^2 omega^2
  2. From the converged G_vv(tau), build F(tau) = f_psi'(tau)
     = E[(1-tanh^2 v(t))(1-tanh^2 v(t+tau))] on the full tau grid (again exact
     quadrature). The profile is called F here, not g, because g is now the
     adaptation strength.
  3. Build the full linear operator whose singularity gives the eigenvalue
     condition, using spectral (FFT-based) differentiation matrices D1, D2,
     D4 acting on the tau-profile x(tau):

       tau_w^2 x'''' + [R0(lam) + p sigmaJ^2 tau_w^2 F(tau)] x''
           + 2 p sigmaJ^2 tau_w^2 F'(tau) x'
           + [a(lam)^2 - p sigmaJ^2 (tau_w lam + 1)^2 F(tau)
              + p sigmaJ^2 tau_w^2 F''(tau)] x = 0

     with a(lam)  = tau_w lam^2 + (1+tau_w) lam + (1+g),
          h(lam)  = 2 tau_w lam + 1 + tau_w,
          R0(lam) = 2 tau_w a(lam) - h(lam)^2.

  4. When sigma_v=0, the trivial (order) branch has c0 = G_vv(0) = 0
     exactly, so v(t) = 0 identically and F(tau) = 1 for ALL tau exactly.
     With sigma_v>0, c0 is generically nonzero everywhere, so there is no
     exact trivial branch -- F(tau) is whatever the noisy self-consistent
     profile gives, and step 5 applies uniformly.

  5. lambda_m is found via the polynomial eigenvalue problem: for a fixed
     tau-profile F(tau), the discretized operator A(lambda) is exactly a
     degree-4 matrix polynomial in lambda. Linearizing it into a companion
     generalized eigenvalue problem of size 4N and solving with LAPACK
     (scipy.linalg.eig) returns ALL eigenvalues directly. lambda_m is the
     maximum real part among the finite eigenvalues.
     (The file also keeps the earlier real-lambda scan + brentq approach,
     find_lambda_m / find_lambda_m_order_phase, unused by default -- kept
     for comparison/fallback.)

Usage:
    python3 solve2d.py [sigma_v] [time_budget] [g]   # runs the grid, saves .npz
"""

import numpy as np
import time
import scipy.linalg as sla
from scipy.optimize import brentq

# ---------------- fixed model parameters ----------------
G_ADAPT = 2.00   # adaptation strength g (default; can be overridden at the prompt / argv)
p = 1.0          # fully connected

# ---------------- tau grid (periodic, FFT convention) ----------------
N = 200
dtau = 0.1
L = N * dtau
tau = np.arange(N) * dtau
tau_signed = np.where(tau <= L / 2, tau, tau - L)
omega = 2 * np.pi * np.fft.fftfreq(N, d=dtau)

# ---------------- Gauss-Hermite quadrature for Gaussian expectations ----------------
GH_DEG = 18
gh_x, gh_w = np.polynomial.hermite.hermgauss(GH_DEG)
z1_nodes = np.sqrt(2.0) * gh_x
w1 = gh_w / np.sqrt(np.pi)
Zi, Zj = np.meshgrid(z1_nodes, z1_nodes, indexing='ij')
Wij = np.outer(w1, w1)


def bivariate_stats(c0, rho_array):
    """Vectorized E[tanh(v1)tanh(v2)] and E[(1-tanh^2 v1)(1-tanh^2 v2)]
    for v1=sqrt(c0) z1, v2=sqrt(c0)(rho z1 + sqrt(1-rho^2) z2)."""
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
    Cdd = np.sum(Wij[None, :, :] * sech2_v1[None, :, :] * sech2_v2, axis=(1, 2))
    return Cpsipsi, Cdd


def D_omega(tw):
    """|P(i omega)|^2 with P(s) = (s+1)(tau_w s+1) + g."""
    return (tw ** 2) * omega ** 4 + (1 - 2 * G_ADAPT * tw + tw ** 2) * omega ** 2 + (1 + G_ADAPT) ** 2


def d_omega(tw):
    """|B(i omega)|^2 with B(s) = tau_w s + 1."""
    return (tw ** 2) * omega ** 2 + 1.0


def kernel_K(tw, tau_array=None):
    """Exact K(tau) = inverse Fourier transform of d(omega)/D(omega) (SM Eq. kernelexplicit).
    K(tau) is the autocorrelation of a single uncoupled unit driven by white noise
    of unit intensity, so the noise contribution to G_vv is exactly sigma_v^2 * K(tau)."""
    if tau_array is None:
        tau_array = tau_signed
    if tw < 1e-9:
        beta = 1 + G_ADAPT
        return np.exp(-beta * np.abs(tau_array)) / (2 * beta)
    A2 = 1 - 2 * G_ADAPT * tw + tw ** 2
    A3 = (1 + G_ADAPT) ** 2
    kappas = np.sqrt(np.roots([tw ** 2, -A2, A3]).astype(complex))
    kappas = np.array([k if k.real > 0 else -k for k in kappas])
    k1, k2 = kappas
    a1 = (1 - tw ** 2 * k1 ** 2) / (2 * tw ** 2 * k1 * (k2 ** 2 - k1 ** 2))
    a2 = (1 - tw ** 2 * k2 ** 2) / (2 * tw ** 2 * k2 * (k1 ** 2 - k2 ** 2))
    return np.real(a1 * np.exp(-k1 * np.abs(tau_array)) + a2 * np.exp(-k2 * np.abs(tau_array)))


def solve_Gvv(sigmaJ, tw, sigma_v=0.0, c0_guess=0.4, alpha=0.4, tol=1e-9, maxiter=4000):
    """Self-consistency for G_vv(tau) (SM Eq. Gfourier / picard):

        G_vv(tau) = sigma_v^2 K(tau) + p sigmaJ^2 F^-1[ (d/D) F[C_psipsi] ](tau)

    The noise term uses the exact kernel K (no stray dtau factor from the
    unnormalized FFT), which also makes the kink c1 = -sigma_v^2/2 exact.
    Convergence is judged on the whole profile (max norm)."""
    K = kernel_K(tw)
    h = d_omega(tw) / D_omega(tw)
    Gvv = c0_guess * np.exp(-np.abs(tau_signed))
    it = 0
    for it in range(maxiter):
        c0 = max(Gvv[0], 1e-12)
        Cpp, _ = bivariate_stats(c0, Gvv / c0)
        Gnew = sigma_v ** 2 * K + p * sigmaJ ** 2 * np.real(np.fft.ifft(h * np.fft.fft(Cpp)))
        err = np.max(np.abs(Gnew - Gvv))
        Gvv = alpha * Gnew + (1 - alpha) * Gvv
        if err < tol * max(c0, 1e-3) or Gvv[0] < 1e-10:
            break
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


def fpsi_profile(Gvv):
    """Returns F = f_psi'(tau) and its first two tau-derivatives."""
    if Gvv[0] < 1e-8:                      # trivial branch (sigma_v = 0): F = 1 exactly
        return np.ones(N), np.zeros(N), np.zeros(N)
    c0 = max(Gvv[0], 1e-10)
    rho = Gvv / c0
    _, F = bivariate_stats(c0, rho)
    Fp = D1mat @ F
    Fpp = D2mat @ F
    return F, Fp, Fpp


def build_A(lam, sigmaJ, tw, F, Fp, Fpp):
    a = tw * lam ** 2 + (1 + tw) * lam + (1 + G_ADAPT)
    h = 2 * tw * lam + 1 + tw
    R0 = 2 * tw * a - h ** 2
    coeff_x2 = R0 + p * sigmaJ ** 2 * tw ** 2 * F
    coeff_x1 = 2 * p * sigmaJ ** 2 * tw ** 2 * Fp
    coeff_x0 = a ** 2 - p * sigmaJ ** 2 * (tw * lam + 1) ** 2 * F + p * sigmaJ ** 2 * tw ** 2 * Fpp
    return (tw ** 2) * D4mat + (coeff_x2[:, None] * D2mat) + (coeff_x1[:, None] * D1mat) + np.diag(coeff_x0)


def signed_logdet(lam, sigmaJ, tw, F, Fp, Fpp):
    """Continuous real-valued proxy for det(A(lambda)): sign*log|det|."""
    A = build_A(lam, sigmaJ, tw, F, Fp, Fpp)
    sign, logabsdet = np.linalg.slogdet(A)
    if sign == 0:
        return 0.0
    return sign * logabsdet


def sign_det(lam, sigmaJ, tw, F, Fp, Fpp):
    A = build_A(lam, sigmaJ, tw, F, Fp, Fpp)
    sign, _ = np.linalg.slogdet(A)
    return sign


def find_lambda_m(sigmaJ, tw, F, Fp, Fpp, lam_lo=-3.0, lam_hi=3.0, coarse_n=161):
    """(Fallback, unused by default.) Max real root of det(A(lambda))=0 over
    real lambda, by tiered sign scans refined with brentq on signed_logdet."""
    def scan(lo, hi, n):
        lams = np.linspace(lo, hi, n)
        signs = np.array([sign_det(l, sigmaJ, tw, F, Fp, Fpp) for l in lams])
        return [(lams[i], lams[i + 1]) for i in range(len(lams) - 1)
                if signs[i] != signs[i + 1] and signs[i] != 0 and signs[i + 1] != 0]

    brackets = scan(lam_lo, lam_hi, coarse_n)
    brackets += scan(-0.5, 0.5, 601)

    near_zero = [br for br in brackets if -0.15 < br[0] < 0.15]
    if not near_zero:
        brackets += scan(-0.05, 0.05, 1201)
        near_zero = [br for br in brackets if -0.15 < br[0] < 0.15]
        if not near_zero:
            brackets += scan(-0.01, 0.01, 2001)

    if not brackets:
        return None
    best_root = -np.inf
    for a, bb in brackets:
        try:
            root = brentq(signed_logdet, a, bb, args=(sigmaJ, tw, F, Fp, Fpp), xtol=1e-12, rtol=1e-13)
        except ValueError:
            continue
        best_root = max(best_root, root)
    return best_root if best_root > -np.inf else None


def find_lambda_m_order_phase(sigmaJ, tw):
    """(Fallback, unused by default.) Exact treatment of the trivial (c0=0)
    branch: F(tau)=1, so every grid frequency omega_k is an exact eigenmode.
    Uses the dispersion relation
        tau_w^2 k^4 - R0 k^2 + a^2 = p sigmaJ^2 (B^2 + tau_w^2 k^2),  B = tau_w lam + 1.
    Returns the max real part over all of them."""
    apoly = np.poly1d([tw, 1 + tw, 1 + G_ADAPT])
    a2poly = apoly * apoly
    h_poly = np.poly1d([2 * tw, 1 + tw])
    R0poly = apoly * (2 * tw) - h_poly * h_poly
    lin = np.poly1d([p * sigmaJ ** 2 * tw ** 2, 2 * p * sigmaJ ** 2 * tw, p * sigmaJ ** 2])  # p sJ^2 B^2

    best_real = -np.inf
    for wv in np.unique(np.abs(omega)):
        const_term = tw ** 2 * wv ** 4 - wv ** 2 * p * sigmaJ ** 2 * tw ** 2
        Q = a2poly - R0poly * (wv ** 2) - lin + np.poly1d([const_term])
        roots = Q.r
        r = roots[np.argmax(roots.real)]
        if r.real > best_real:
            best_real = r.real
    return best_real


def lambda_m_polynomial_eig(sigmaJ, tw, F, Fp, Fpp, finite_thresh=1e6):
    """
    Exact solve of the full tau-profile eigenvalue problem via companion
    linearization of the matrix polynomial

        A(lambda) = M4 lambda^4 + M3 lambda^3 + M2 lambda^2 + M1 lambda + M0,

    into a generalized eigenvalue problem of size 4N,
        y = (x, lambda x, lambda^2 x, lambda^3 x),  A_lin y = lambda B_lin y,
    solved by LAPACK (all eigenvalues at once). lambda_m is the maximum real
    part among the finite eigenvalues (tau_w=0 makes M4=M3=0, so some
    eigenvalues are infinite; they are filtered out via finite_thresh).
    """
    I = np.eye(N)
    gA = G_ADAPT

    # a(lam) = tw*lam^2 + (1+tw)*lam + (1+g);  a(lam)^2 coeffs (lam^4..0)
    a2_4 = tw**2
    a2_3 = 2*tw*(1 + tw)
    a2_2 = (1 + tw)**2 + 2*tw*(1 + gA)
    a2_1 = 2*(1 + tw)*(1 + gA)
    a2_0 = (1 + gA)**2

    # R0(lam) = 2 tw a(lam) - h(lam)^2 ; coeffs (lam^2..0); R0_0 = -A2
    R0_2 = -2*tw**2
    R0_1 = -2*tw*(1 + tw)
    R0_0 = -(1 - 2*gA*tw + tw**2)

    # B(lam)^2 = (tw*lam + 1)^2 coeffs (lam^2..0)
    E2_2 = tw**2
    E2_1 = 2*tw
    E2_0 = 1.0

    diag_F = np.diag(F)

    M4 = a2_4 * I
    M3 = a2_3 * I
    M2 = R0_2*D2mat + a2_2*I - p*sigmaJ**2*E2_2*diag_F
    M1 = R0_1*D2mat + a2_1*I - p*sigmaJ**2*E2_1*diag_F
    M0 = (tw**2)*D4mat + R0_0*D2mat + p*sigmaJ**2*tw**2*(diag_F @ D2mat) \
         + 2*p*sigmaJ**2*tw**2*(np.diag(Fp) @ D1mat) \
         + a2_0*I - p*sigmaJ**2*E2_0*diag_F + p*sigmaJ**2*tw**2*np.diag(Fpp)

    Z = np.zeros((N, N))
    A_lin = np.block([[Z,    I,    Z,    Z],
                      [Z,    Z,    I,    Z],
                      [Z,    Z,    Z,    I],
                      [-M0, -M1, -M2, -M3]])
    B_lin = np.block([[I, Z, Z, Z],
                      [Z, I, Z, Z],
                      [Z, Z, I, Z],
                      [Z, Z, Z, M4]])

    eigs = sla.eigvals(A_lin, B_lin)
    finite = eigs[np.isfinite(eigs.real) & (np.abs(eigs) < finite_thresh)]
    if finite.size == 0:
        return np.nan
    return finite[np.argmax(finite.real)].real


def lambda_m_at(sigmaJ, tw, sigma_v=0.0):
    """Full pipeline at one (sigmaJ, tau_w, sigma_v) point: returns (lambda_m, c0).
    Noise enters only through the Gvv self-consistency; the replica equation
    has no explicit sigma_v term."""
    Gvv, _ = solve_Gvv(sigmaJ, tw, sigma_v=sigma_v)
    c0 = Gvv[0]
    F, Fp, Fpp = fpsi_profile(Gvv)
    lam = lambda_m_polynomial_eig(sigmaJ, tw, F, Fp, Fpp)
    return lam, c0


if __name__ == "__main__":
    import os
    import sys

    # Prompts (or command-line arguments: python solve2d.py sigma_v time_budget g)
    if len(sys.argv) > 1:
        SIGMA_V = float(sys.argv[1])
    else:
        raw = input("Enter sigma_v (noise level), or press Enter for 0.0: ").strip()
        SIGMA_V = float(raw) if raw else 0.0

    if len(sys.argv) > 2:
        time_budget = float(sys.argv[2])
    else:
        raw = input("Enter a time budget in seconds, or press Enter to run to completion: ").strip()
        time_budget = float(raw) if raw else 1e9

    if len(sys.argv) > 3:
        G_ADAPT = float(sys.argv[3])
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
    # Noise level and g are both in the filename (make_plot.py builds the same name).
    ckpt = os.path.join(OUTPUT_DIR, f"lyap_grid_sigmav_{SIGMA_V:.3f}_g_{G_ADAPT:.3f}.npz")

    fresh_grid = True
    if os.path.exists(ckpt):
        d = np.load(ckpt)
        # Only resume if the checkpoint's grid and g EXACTLY match the current ones.
        same_shape = (d["lam_grid"].shape == (len(tauw_grid), len(sigmaJ_grid)))
        same_grid = (same_shape
                     and np.allclose(d["sigmaJ_grid"], sigmaJ_grid)
                     and np.allclose(d["tauw_grid"], tauw_grid)
                     and "g" in d.files and np.isclose(float(d["g"]), G_ADAPT))
        if same_grid:
            lam_grid = d["lam_grid"].copy()
            c0_grid = d["c0_grid"].copy()
            fresh_grid = False
            print(f"resuming from checkpoint: {np.sum(~np.isnan(lam_grid))}/{lam_grid.size} done")
        else:
            print(f"WARNING: existing checkpoint at {ckpt} has a different grid or g "
                  f"(shape {d['lam_grid'].shape}) than the one currently defined here "
                  f"(shape {(len(tauw_grid), len(sigmaJ_grid))}). Ignoring it and starting "
                  "a fresh grid -- rename/delete the old file if you want to keep it.")
    if fresh_grid:
        lam_grid = np.full((len(tauw_grid), len(sigmaJ_grid)), np.nan)
        c0_grid = np.full_like(lam_grid, np.nan)

    def save_checkpoint():
        """Save the grid; if the write fails (e.g. the disk turns read-only
        mid-run), fall back to the temp folder instead of crashing."""
        global ckpt
        data = dict(sigmaJ_grid=sigmaJ_grid, tauw_grid=tauw_grid, lam_grid=lam_grid,
                    c0_grid=c0_grid, sigma_v=SIGMA_V, g=G_ADAPT, p=p)
        try:
            np.savez(ckpt, **data)
        except OSError as e:
            fallback = os.path.join(tempfile.gettempdir(), os.path.basename(ckpt))
            print(f"WARNING: could not write {ckpt} ({e}); saving to {fallback} instead")
            np.savez(fallback, **data)
            ckpt = fallback

    print(f"sigma_v = {SIGMA_V}, g = {G_ADAPT}")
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
            lam, c0 = lambda_m_at(sJ, tw, sigma_v=SIGMA_V)
            lam_grid[i, j] = lam
            c0_grid[i, j] = c0
            print(f"tau_w={tw:.3f}  sigmaJ={sJ:.3f}  lambda_m={lam:.4f}  c0={c0:.4f}  "
                  f"[{time.time()-t0:.2f}s, total {time.time()-t_start:.1f}s]", flush=True)
        if not done:
            break
        save_checkpoint()  # checkpoint after each row

    save_checkpoint()
    remaining = int(np.sum(np.isnan(lam_grid)))
    print(f"Saved to {ckpt}. Remaining NaN points: {remaining}")
