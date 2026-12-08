"""
Direct network-simulation estimate of the maximal Lyapunov exponent lambda_max
over a (sigma_J, tau_w) grid, for the two-time-scale rate-unit network

    dv_i/dt = -v_i - w_i - sum_j J_ij tanh(v_j) + sigma_v * xi_i(t)
    dw_i/dt = (v_i - b * w_i) / tau_w

(the cubic FitzHugh-Nagumo term is kept in the code but multiplied by 0,
exactly as in the reference script, so it can be switched back on by
deleting the "0*" prefix).

J is a random matrix with connection probability p: each entry is nonzero
with probability p, and nonzero entries are drawn i.i.d. N(0, sigma_J^2/(n*p))
so that the row-sum variance is sigma_J^2/n regardless of p (p=1 recovers
the fully-connected Gaussian coupling used in the reference script).

lambda_max is estimated with the standard two-trajectory method (Benettin/
Wolf): a reference trajectory and a perturbed one are integrated together
under a COMMON noise realization xi_i(t) (so what's measured is genuine
trajectory divergence, not noise-driven separation), with periodic
renormalization of the separation vector back to size eps.

Integration uses a fixed-step scheme rather than solve_ivp, since the grid x
realizations sweep requires many short integrations and solve_ivp's per-call
overhead would dominate: Euler-Maruyama for v, and the EXACT exponential update
for the linear w equation, w -> e^{-b dt/tau_w} w + (1 - e^{-b dt/tau_w}) v/b,
which is accurate and stable for any tau_w (plain Euler on w is coarse when
dt/tau_w is not small, e.g. dt/tau_w = 0.2 at dt = 0.02, tau_w = 0.1).

Fixes relative to the previous version (all three biased lambda_max):
  1. RANDOM INITIAL CONDITION. v = w = 0 is a fixed point of the network.
     Without noise it is never left, so the old code measured the growth rate
     of the unstable fixed point instead of the Lyapunov exponent of the chaotic
     state (e.g. 1.55 instead of ~0.07 at sigma_J=3, tau_w=1.25, sigma_v=0).
  2. ALIGNMENT BURN-IN. The perturbation starts in a random direction; its
     log-growth is counted only after ALIGN_T, once it has rotated into the
     fastest-growing direction. Counting from the start biases lambda_max down.
  3. SMALLER STEP AND EXACT w-UPDATE (see above); longer measurement window.
The checkpoint name carries the tag "v2" so that old checkpoints, made with the
biased version, are never resumed by mistake.

Usage: edit the CONFIG block below, then run
    python simulate_lyapunov_grid.py
It saves a checkpoint (.npz) after every sigma_J row so a long sweep can
be interrupted/resumed, then produces the phase-diagram plot at the end
(or by re-running plot_from_checkpoint() alone once a checkpoint exists).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, ListedColormap

# ============================== CONFIG ===================================
N = 1000          # number of neurons
R = 10           # number of independent realizations averaged per grid point
SIGMA_V = 0.0001    # noise standard deviation
B = 0.8          # adaptation damping (fixed)
P = 1.0          # connection probability / sparsity of J (fixed, 1 = dense)

N_SIGMAJ = 40    # grid resolution along sigma_J (reduce for a quick test)
N_TAUW = 20      # grid resolution along tau_w
SIGMAJ_RANGE = (0.0, 4.0)
TAUW_RANGE = (0.1, 2.0)

T0 = 30.0        # transient time discarded before measuring divergence
ALIGN_T = 30.0   # burn-in: separation is renormalized but NOT counted, so the
                 # perturbation can align with the leading Lyapunov direction
T = 100.0        # duration over which lambda_max is accumulated
DT = 0.01        # step size (Euler-Maruyama for v, exact exponential for w)
IC_STD = 0.5     # std of the random initial condition for v (w starts at v/b)
EPS = 1e-8       # initial/renormalized separation size

SEED = 0         # base RNG seed (each grid point/realization gets its own stream)

OUTPUT_DIR = "."  # where the checkpoint (.npz) and figure are written
CKPT_NAME = f"sim_lyap_grid_v2_n{N}_r{R}_sigmav_{SIGMA_V:.3f}.npz"
# ===========================================================================


def sample_J(n, sigmaJ, p, rng):
    """Random coupling matrix: entry nonzero w.p. p, then ~N(0, sigmaJ^2/(n*p))."""
    if p >= 1.0:
        return rng.normal(0.0, sigmaJ / np.sqrt(n), size=(n, n))
    mask = rng.random((n, n)) < p
    J = np.zeros((n, n))
    J[mask] = rng.normal(0.0, sigmaJ / np.sqrt(n * p), size=mask.sum())
    return J


def lyapunov_exponent_sde(n, sigmaJ, tauw, sigma_v, b, p, rng,
                          T0=T0, ALIGN_T=ALIGN_T, T=T, dt=DT, eps=EPS, ic_std=IC_STD):
    """One realization of the Benettin two-trajectory lambda_max estimate:
    random start, transient, alignment burn-in, then measurement."""
    J = sample_J(n, sigmaJ, p, rng)
    sqrt_dt = np.sqrt(dt)
    ew = np.exp(-b * dt / tauw)               # exact decay factor of w over one step

    # random start: v = w = 0 is a fixed point and, without noise, is never left
    v = ic_std * rng.standard_normal(n)
    w = v / b

    def step(v, w, xi):
        v_new = v + (-v - w - J @ np.tanh(v)) * dt + sigma_v * sqrt_dt * xi
        w_new = ew * w + (1.0 - ew) * v / b   # exact for tau_w dw/dt = v - b w at fixed v
        return v_new, w_new

    # --- transient: let the reference trajectory settle onto its attractor ---
    for _ in range(int(T0 / dt)):
        v, w = step(v, w, rng.standard_normal(n))
        if not (np.all(np.isfinite(v)) and np.all(np.isfinite(w))):
            return np.nan

    # --- initialize the perturbed twin ---
    delta = rng.standard_normal(2 * n)
    delta /= np.linalg.norm(delta)
    v2 = v + eps * delta[:n]
    w2 = w + eps * delta[n:]

    n_align = int(ALIGN_T / dt)
    n_steps = int(T / dt)
    lyap_sum = 0.0
    for k in range(n_align + n_steps):
        xi = rng.standard_normal(n)           # SAME noise for both trajectories
        v, w = step(v, w, xi)
        v2, w2 = step(v2, w2, xi)

        dv, dw = v2 - v, w2 - w
        norm_delta = np.sqrt(np.sum(dv * dv) + np.sum(dw * dw))
        if not np.isfinite(norm_delta) or norm_delta == 0.0:
            return np.nan

        if k >= n_align:                      # count only after the alignment burn-in
            lyap_sum += np.log(norm_delta / eps)

        scale = eps / norm_delta
        v2 = v + dv * scale
        w2 = w + dw * scale

    return lyap_sum / (n_steps * dt)


def run_sweep():
    sigmaJ_vals = np.linspace(*SIGMAJ_RANGE, N_SIGMAJ)
    tauw_vals = np.linspace(*TAUW_RANGE, N_TAUW)
    SJ, TW = np.meshgrid(sigmaJ_vals, tauw_vals)

    lam_grid = np.full((N_TAUW, N_SIGMAJ), np.nan)
    n_dropped = np.zeros((N_TAUW, N_SIGMAJ), dtype=int)   # realizations that diverged
    ckpt_path = os.path.join(OUTPUT_DIR, CKPT_NAME)

    # resume from checkpoint if one already exists for these settings
    start_j = 0
    if os.path.exists(ckpt_path):
        d = np.load(ckpt_path)
        if (d["sigmaJ_vals"].shape == sigmaJ_vals.shape and
                np.allclose(d["sigmaJ_vals"], sigmaJ_vals) and
                np.allclose(d["tauw_vals"], tauw_vals)):
            lam_grid = d["lam_grid"]
            if "n_dropped" in d:
                n_dropped = d["n_dropped"]
            done_cols = np.where(~np.all(np.isnan(lam_grid), axis=0) | (n_dropped.sum(axis=0) > 0))[0]
            start_j = (done_cols.max() + 1) if len(done_cols) else 0
            print(f"Resuming from checkpoint at sigma_J column {start_j}/{N_SIGMAJ}")

    rng_master = np.random.default_rng(SEED)

    for j in range(start_j, N_SIGMAJ):
        sigmaJ = sigmaJ_vals[j]
        for i, tauw in enumerate(tauw_vals):
            vals = []
            for r in range(R):
                rng = np.random.default_rng(rng_master.integers(1 << 63))
                lam = lyapunov_exponent_sde(N, sigmaJ, tauw, SIGMA_V, B, P, rng)
                vals.append(lam)
            vals = np.array(vals)
            n_dropped[i, j] = int(np.sum(~np.isfinite(vals)))
            lam_grid[i, j] = np.nanmean(vals) if n_dropped[i, j] < R else np.nan
            print(f"sigma_J={sigmaJ:.3f}  tau_w={tauw:.3f}  "
                  f"lambda_max={lam_grid[i, j]:.4f}  (n={N}, r={R}"
                  + (f", {n_dropped[i, j]} diverged and dropped)" if n_dropped[i, j] else ")"))

        np.savez(ckpt_path, sigmaJ_vals=sigmaJ_vals, tauw_vals=tauw_vals,
                 lam_grid=lam_grid, n_dropped=n_dropped, N=N, R=R, SIGMA_V=SIGMA_V, B=B, P=P,
                 T0=T0, ALIGN_T=ALIGN_T, T=T, DT=DT)
        print(f"  -> checkpoint saved ({j + 1}/{N_SIGMAJ} columns done)")

    return sigmaJ_vals, tauw_vals, lam_grid


def plot_from_checkpoint(ckpt_path=None):
    ckpt_path = ckpt_path or os.path.join(OUTPUT_DIR, CKPT_NAME)
    d = np.load(ckpt_path)
    sigmaJ_vals, tauw_vals, lam_grid = d["sigmaJ_vals"], d["tauw_vals"], d["lam_grid"]
    n, r, sigma_v = int(d["N"]), int(d["R"]), float(d["SIGMA_V"])
    SJ, TW = np.meshgrid(sigmaJ_vals, tauw_vals)

    # Same color scheme as the full-profile / simulated N=500 phase diagrams:
    # a diverging rainbow colormap with a hard hue break at lambda_m=0.
    vmax, vmin = 0.1, -2.5
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    _neg = plt.cm.rainbow(np.linspace(0.0, 0.40, 128))
    _pos = plt.cm.rainbow(np.linspace(0.60, 1.0, 128))
    cmap = ListedColormap(np.vstack([_neg, _pos]), name="rainbow_diverging")

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.pcolormesh(SJ, TW, lam_grid, shading="gouraud", cmap=cmap, norm=norm)

    cs = ax.contour(SJ, TW, lam_grid, levels=[0.0], colors="black", linewidths=1.8)
    ax.clabel(cs, fmt="critical line", fontsize=8)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_ticks([vmin, -2.0, -1.5, -1.0, -0.5, 0.0, vmax])
    cbar.set_label(r"$\lambda_m$ (max Lyapunov exponent)", fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    ax.set_xlim(sigmaJ_vals.min(), sigmaJ_vals.max())
    ax.set_ylim(tauw_vals.min(), tauw_vals.max())
    ax.set_xlabel(r"$\sigma_J$", fontsize=16)
    ax.set_ylabel(r"$\tau_w$", fontsize=16)
    ax.tick_params(axis="both", which="major", labelsize=13)
    ax.set_title(f"Direct network simulation, $n={n}$, $r={r}$, $\\sigma_v={sigma_v:.3f}$\n"
                 "red = chaotic ($\\lambda_m>0$), blue/green = ordered ($\\lambda_m<0$)",
                 fontsize=13)

    plt.tight_layout()
    outpath = os.path.join(
        OUTPUT_DIR, f"sim_lyapunov_phase_diagram_v2_n{n}_r{r}_sigmav_{sigma_v:.3f}.png")
    plt.savefig(outpath, dpi=180)
    print(f"saved plot to {outpath}")


if __name__ == "__main__":
    run_sweep()
    plot_from_checkpoint()