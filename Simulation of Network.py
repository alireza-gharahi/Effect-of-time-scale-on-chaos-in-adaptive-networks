"""
network_sde_simulate.py
========================

SIMULATION + CSV EXPORT half of the sparse E-I network toolkit.

This file contains everything needed to run the network simulations
(single trajectories, two-initial-condition pairs, and full parameter
sweeps) and save all the results -- raw trajectories, coupling matrices,
autocorrelation, and trajectory-distance curves -- to CSV files. It does
NOT depend on matplotlib and does no plotting at all.

Typical workflow
-----------------
1. Run this file (or call `run_parameter_sweep` + `export_parameter_sweep_to_csv`
   from your own script) once, with whatever (sigma_J, tau_w) combinations,
   noise level, network size, etc. you want. This is the slow part (it
   solves the ODEs), so you only want to do it once per parameter set.
2. Separately, use `network_sde_plot.py` (`load_parameter_sweep_from_csv` +
   `plot_parameter_sweep`) as many times as you like to reload the saved
   CSVs and experiment with different plot formatting -- WITHOUT
   re-running any simulation.

    v_i'(t)      = -v_i(t) - alpha v_i^3(t) - w_i(t) - sum_j J[i,j] * tanh(v_j(t))  [+ noise(t)] [+ external_input]
    tau_w w_i'(t) = v_i(t) - b * (w_i(t) + beta w_i^3(t))

    v_i(0) = v0,  w_i(0) = 0

J[i,j] ~ Normal(0, sigmaJ / sqrt(N))
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def generate_coupling_matrix(n: int, sigma_J: float, rng: np.random.Generator) -> np.ndarray:
    """J[i,j] ~ Normal(0, sigma_J / sqrt(n))."""
    return rng.normal(loc=0.0, scale=sigma_J / np.sqrt(n), size=(n, n))
 
 


def make_noise_function(T: float, dt_noise: float, noise_std: float,
                         rng: np.random.Generator, kind: str = "linear",
                         n_neurons: int | None = None):
    """
    Build a callable noise(t) that mimics Mathematica's
    Interpolation[Normal[RandomFunction[WhiteNoiseProcess[...], {0, T}]]].
 
    A white-noise value is drawn every `dt_noise` and the callable
    interpolates between samples using `kind` ('linear' to mimic a smooth
    Interpolation object, or 'previous' for a piecewise-constant/held noise).
 
    If noise_std <= 0, returns a function that is identically zero
    (i.e. the deterministic case).
 
    n_neurons : optional int
        If None (default), returns a SHARED/common noise function: the same
        scalar noise(t) is added to every neuron's equation, exactly
        matching the original Mathematica code (a single `noise[t]` term
        reused across all i).
        If given, draws an INDEPENDENT noise realization per neuron and
        returns an array of shape (n_neurons,) at each call -- i.e. private
        noise xi_i(t) for each unit, as is typically assumed in DMFT-style
        treatments of noisy random networks. This is physically different
        from the shared-noise case: shared noise perturbs the whole
        population identically (a common external field), while independent
        noise drives each neuron's idiosyncratic fluctuations directly.
    """
    if noise_std is None or noise_std <= 0:
        if n_neurons is None:
            return lambda t: 0.0
        else:
            return lambda t: np.zeros(n_neurons)
 
    times = np.arange(0.0, T + dt_noise, dt_noise)
 
    if n_neurons is None:
        values = rng.normal(loc=0.0, scale=noise_std, size=times.shape)
        interp = interp1d(times, values, kind=kind, bounds_error=False,
                           fill_value=(values[0], values[-1]))
 
        def noise(t):
            return interp(t)
    else:
        # one independent noise trace per neuron, shape (n_neurons, n_times)
        values = rng.normal(loc=0.0, scale=noise_std, size=(n_neurons, times.shape[0]))
        interp = interp1d(times, values, kind=kind, axis=1, bounds_error=False,
                           fill_value=(values[:, 0], values[:, -1]))
 
        def noise(t):
            return interp(t)
 
    return noise
 
 


def simulate_realization(n: int, v0: float, sigma_J: float, tau_w: float, T: float,
                          b: float = 0.8, noise_std: float = 0.0, dt: float = 1.0,
                          dt_noise: float = 1.0, noise_kind: str = "linear",
                          noise_mode: str = "independent", v0_std: float = 0.0,
                          external_input: float = 0.0,
                          t_start: float = 0.001, seed: int | None = None,
                          method: str = "RK45", max_step: float | None = None,
                          rtol: float = 1e-6, atol: float = 1e-9, alpha: float = 0.0, beta: float = 0.0, gamma: float = 0.0):
    """
    Simulate one realization of the network (one draw of J, one draw of the
    noise process if noise_std > 0).
 
    noise_mode : {"shared", "independent"}
        "shared" (default): one common noise(t) term added identically to
            every neuron's equation, matching your original Mathematica code.
        "independent": each neuron gets its own independent noise
            realization xi_i(t), as typically assumed in DMFT treatments of
            noisy random networks.
    v0_std : float
        If 0 (default), every neuron starts at the same fixed value v_i(0) = v0,
        as before. If > 0, each neuron's initial condition is instead drawn
        independently as v_i(0) ~ Normal(v0, v0_std) (w_i(0) = 0 unchanged
        either way). E.g. for a zero-mean, std=0.1 random initial condition,
        pass v0=0.0, v0_std=0.1.
 
    Returns
    -------
    t : ndarray, shape (n_times,)
    v : ndarray, shape (n, n_times)      -- v_i(t)
    w : ndarray, shape (n, n_times)      -- w_i(t)
    J : ndarray, shape (n, n)            -- coupling matrix used
    """
    rng = np.random.default_rng(seed)
    J = generate_coupling_matrix(n, sigma_J, rng)
 
    if noise_mode == "shared":
        noise = make_noise_function(T, dt_noise, noise_std, rng, kind=noise_kind)
    elif noise_mode == "independent":
        noise = make_noise_function(T, dt_noise, noise_std, rng, kind=noise_kind,
                                     n_neurons=n)
    else:
        raise ValueError('noise_mode must be "shared" or "independent"')
 
    def rhs(t, y):
        v = y[:n]
        w = y[n:]
        coupling = J @ np.tanh(v)
        dv = -v - alpha*(v**3) - gamma*np.tanh(v) - w - coupling + noise(t) + external_input + 0.0*np.sin(0.1*t)
        dw = (v - b * (w + beta*(w**3))) / tau_w
        return np.concatenate([dv, dw])
 
    if v0_std and v0_std > 0:
        v_init = rng.normal(loc=v0, scale=v0_std, size=n)
    else:
        v_init = np.full(n, v0)
    y0 = np.concatenate([v_init, np.zeros(n)])
    t_eval = np.arange(t_start, T, dt)
 
    sol = solve_ivp(rhs, (t_start, T), y0, t_eval=t_eval, method=method,
                     max_step=max_step if max_step is not None else np.inf,
                     rtol=rtol, atol=atol)
 
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")
 
    v = sol.y[:n, :]
    w = sol.y[n:, :]
    return sol.t, v, w, J
 
 


def simulate_two_ic_trajectories(n: int, v0: float, sigma_J: float, tau_w: float, T: float,
                                  b: float = 0.8, noise_std: float = 0.0, dt: float = 1.0,
                                  dt_noise: float = 1.0, noise_kind: str = "linear",
                                  noise_mode: str = "independent", v0_std: float = 0.0,
                                  ic2_perturbation_std: float = 0.05,
                                  external_input: float = 0.0,
                                  t_start: float = 0.001, seed: int | None = None,
                                  method: str = "RK45", max_step: float | None = None,
                                  rtol: float = 1e-6, atol: float = 1e-9, alpha: float = 0.0, beta: float = 0.0, gamma: float = 0.0):
    """
    Simulate the SAME network realization (same coupling matrix J, and the
    same noise realization if noise_std > 0) TWICE, starting from two
    different initial conditions -- a cross-trajectory sensitivity-to-
    initial-conditions diagnostic (same underlying idea as a Lyapunov
    exponent, but expressed as a bounded correlation curve over time rather
    than an exponential growth rate).

    IC1 (trajectory 1): v_i(0) ~ Normal(v0, v0_std) per neuron (or the fixed
        value v0 if v0_std == 0), same convention as simulate_realization.
    IC2 (trajectory 2): IC1 + Normal(0, ic2_perturbation_std) per neuron --
        i.e. a perturbed version of IC1, with the perturbation size
        controlled by `ic2_perturbation_std`. This guarantees the two
        trajectories always start from genuinely different points, even
        when v0_std == 0 (a fixed, identical starting point for IC1 across
        neurons).

    Everything else (J, noise, b, tau_w, external_input) is IDENTICAL
    between the two trajectories, so any divergence between them over time
    is attributable purely to the difference in initial conditions.

    Returns
    -------
    t : ndarray, shape (n_times,)
    v1, w1 : ndarray, shape (n, n_times)  -- trajectory 1 (from IC1)
    v2, w2 : ndarray, shape (n, n_times)  -- trajectory 2 (from IC2)
    J : ndarray, shape (n, n)             -- the shared coupling matrix
    """
    rng = np.random.default_rng(seed)
    J = generate_coupling_matrix(n, sigma_J, rng)

    if noise_mode == "shared":
        noise = make_noise_function(T, dt_noise, noise_std, rng, kind=noise_kind)
    elif noise_mode == "independent":
        noise = make_noise_function(T, dt_noise, noise_std, rng, kind=noise_kind,
                                     n_neurons=n)
    else:
        raise ValueError('noise_mode must be "shared" or "independent"')

    def rhs(t, y):
        v = y[:n]
        w = y[n:]
        coupling = J @ np.tanh(v)
        dv = -v - alpha*(v**3) - gamma*np.tanh(v) - w - coupling + noise(t) + external_input
        dw = (v - b * (w + beta*(w**3))) / tau_w
        return np.concatenate([dv, dw])

    if v0_std and v0_std > 0:
        v_init_1 = rng.normal(loc=v0, scale=v0_std, size=n)
    else:
        v_init_1 = np.full(n, v0)
    v_init_2 = v_init_1 + rng.normal(loc=0.0, scale=ic2_perturbation_std, size=n)

    t_eval = np.arange(t_start, T, dt)

    y0_1 = np.concatenate([v_init_1, np.zeros(n)])
    sol1 = solve_ivp(rhs, (t_start, T), y0_1, t_eval=t_eval, method=method,
                      max_step=max_step if max_step is not None else np.inf,
                      rtol=rtol, atol=atol)
    if not sol1.success:
        raise RuntimeError(f"Integration failed (trajectory 1): {sol1.message}")

    y0_2 = np.concatenate([v_init_2, np.zeros(n)])
    sol2 = solve_ivp(rhs, (t_start, T), y0_2, t_eval=t_eval, method=method,
                      max_step=max_step if max_step is not None else np.inf,
                      rtol=rtol, atol=atol)
    if not sol2.success:
        raise RuntimeError(f"Integration failed (trajectory 2): {sol2.message}")

    v1, w1 = sol1.y[:n, :], sol1.y[n:, :]
    v2, w2 = sol2.y[:n, :], sol2.y[n:, :]
    return sol1.t, v1, w1, v2, w2, J
 
 


def run_ensemble(n_realizations: int, n: int, v0: float, sigma_J: float, tau_w: float,
                  T: float, b: float = 0.8, noise_std: float = 0.0, dt: float = 1.0,
                  dt_noise: float = 1.0, noise_kind: str = "linear", noise_mode: str = "independent",
                  v0_std: float = 0.0, external_input: float = 0.0,
                  t_start: float = 0.001, base_seed: int | None = None,
                  method: str = "RK45", max_step: float | None = None,
                  verbose: bool = True, alpha: float = 0.0, beta: float = 0.0, gamma: float = 0.0):
    """
    Run `n_realizations` independent realizations (each with its own random
    J, and its own noise draw if noise_std > 0) and stack the results.
 
    noise_mode : {"shared", "independent"} -- see simulate_realization for
        details. "shared" (default) matches your original Mathematica code
        (one common noise term for the whole population); "independent"
        gives each neuron its own private noise realization.
    v0_std : float
        If 0 (default), every neuron starts at v_i(0) = v0, as before. If > 0,
        each neuron's initial condition is drawn independently (and freshly
        for each realization) as v_i(0) ~ Normal(v0, v0_std). E.g. for a
        zero-mean, std=0.1 random initial condition, pass v0=0.0, v0_std=0.1.
 
    Returns
    -------
    t : ndarray, shape (n_times,)
    V : ndarray, shape (n_realizations, n, n_times)   -- v_i(t) for each realization
    W : ndarray, shape (n_realizations, n, n_times)   -- w_i(t) for each realization
    Js : list of ndarray, length n_realizations       -- coupling matrices used
    """
    V_list, W_list, J_list = [], [], []
    t_ref = None
    for s in range(n_realizations):
        seed = None if base_seed is None else base_seed + s
        t, v, w, J = simulate_realization(
            n=n, v0=v0, sigma_J=sigma_J, tau_w=tau_w, T=T, b=b,
            noise_std=noise_std, dt=dt, dt_noise=dt_noise, noise_kind=noise_kind,
            noise_mode=noise_mode, v0_std=v0_std, external_input=external_input, t_start=t_start, seed=seed,
            method=method, max_step=max_step, alpha=alpha, beta=beta, gamma=gamma
        )
        if t_ref is None:
            t_ref = t
        V_list.append(v)
        W_list.append(w)
        J_list.append(J)
        if verbose:
            print(f"realization {s + 1}/{n_realizations} done")
 
    V = np.stack(V_list, axis=0)
    W = np.stack(W_list, axis=0)
    return t_ref, V, W, J_list




def run_ensemble_two_ic(n_realizations: int, n: int, v0: float, sigma_J: float, tau_w: float,
                         T: float, b: float = 0.8, noise_std: float = 0.0, dt: float = 1.0,
                         dt_noise: float = 1.0, noise_kind: str = "linear",
                         noise_mode: str = "independent", v0_std: float = 0.0,
                         ic2_perturbation_std: float = 0.05, external_input: float = 0.0,
                         t_start: float = 0.001, base_seed: int | None = None,
                         method: str = "RK45", max_step: float | None = None,
                         verbose: bool = True, alpha: float = 0.0, beta: float = 0.0, gamma: float = 0.0):
    """
    Run `n_realizations` independent realizations, each simulating the SAME
    network TWICE from two different initial conditions (see
    simulate_two_ic_trajectories), and stack the results.

    Returns
    -------
    t : ndarray, shape (n_times,)
    V1, W1 : ndarray, shape (n_realizations, n, n_times) -- trajectory 1 (IC1)
    V2, W2 : ndarray, shape (n_realizations, n, n_times) -- trajectory 2 (IC2)
    Js : list of ndarray, length n_realizations -- coupling matrices used
        (shared between the two trajectories within each realization)
    """
    V1_list, W1_list, V2_list, W2_list, J_list = [], [], [], [], []
    t_ref = None
    for s in range(n_realizations):
        seed = None if base_seed is None else base_seed + s
        t, v1, w1, v2, w2, J = simulate_two_ic_trajectories(
            n=n, v0=v0, sigma_J=sigma_J, tau_w=tau_w, T=T, b=b,
            noise_std=noise_std, dt=dt, dt_noise=dt_noise, noise_kind=noise_kind,
            noise_mode=noise_mode, v0_std=v0_std, ic2_perturbation_std=ic2_perturbation_std,
            external_input=external_input, t_start=t_start, seed=seed,
            method=method, max_step=max_step, alpha=alpha, beta=beta, gamma=gamma
        )
        if t_ref is None:
            t_ref = t
        V1_list.append(v1)
        W1_list.append(w1)
        V2_list.append(v2)
        W2_list.append(w2)
        J_list.append(J)
        if verbose:
            print(f"realization {s + 1}/{n_realizations} done (two-IC)")

    V1 = np.stack(V1_list, axis=0)
    W1 = np.stack(W1_list, axis=0)
    V2 = np.stack(V2_list, axis=0)
    W2 = np.stack(W2_list, axis=0)
    return t_ref, V1, W1, V2, W2, J_list


# ---------------------------------------------------------------------------
# Autocorrelation analysis
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Autocorrelation / cross-correlation / trajectory-distance analysis
# ---------------------------------------------------------------------------

def compute_normalized_autocorrelation(V: np.ndarray, dt: float, T0: float,
                                        max_lag: float, t: np.ndarray | None = None,
                                        mean_mode: str = "none"):
    """
    Variance-normalized autocorrelation as a function of lag tau, averaged
    over a SLIDING window of reference times t0 (from T0 up to
    T_end - max_lag), in addition to averaging over realizations.
 
    For each lag tau:
        c(tau) = < (1/N) sum_i d_i(t0) * d_i(t0 + tau) >_{t0, realizations}
    where d_i(t) depends on `mean_mode` (see below), and the outer average
    is taken over every reference time t0 in [T0, T_end - max_lag] as well
    as over realizations. The result is then normalized by c(0):
        C(tau) = c(tau) / c(0)
 
    Parameters
    ----------
    V : ndarray, shape (n_realizations, n, n_times)  (or (n, n_times) for a
        single realization -- it will be reshaped automatically)
    dt : time step between successive samples in V's time axis
    T0 : transient time to discard; reference times t0 range over
         [T0, T_end - max_lag]
    max_lag : maximum lag (in the same time units as dt) to compute
    t : optional time array matching V's last axis; if provided, T0/max_lag
        are interpreted against actual times rather than assuming t starts
        at 0
    mean_mode : {"population", "none", "temporal"}
        "population" (default): d_i(t) = v_i(t) - mu(t), where mu(t) is the
            CROSS-SECTIONAL population mean at each instant t. This is what
            your original Pearson-style formula specified. NOTE: if the
            network is weakly coupled (small sigma_J) and neurons move in
            near-lockstep, this subtracts out exactly the shared, slowly
            decaying signal you're usually trying to detect, and can make
            weak-coupling runs look artificially decorrelated/noisy.
        "none": d_i(t) = v_i(t), i.e. no mean subtraction at all. This
            matches your original Mathematica `AutCrr` definition and the
            standard DMFT convention (valid when <v_i> = 0 by symmetry for
            a zero-external-field random network). Usually the right choice
            for comparing correlation TIMESCALES across different sigma_J.
        "temporal": d_i(t) = v_i(t) - <v_i>_t, i.e. subtract each neuron's
            own time-average (over the [T0, T_end] window used here) rather
            than the cross-sectional mean. Useful if individual neurons
            settle to distinct nonzero steady-state levels and you want the
            autocorrelation of the fluctuations around each neuron's own
            baseline.
        "temporal_global": subtract the time average of the neuronal average.
 
    Returns
    -------
    lags : ndarray, shape (n_lags,)      -- lag values (time units)
    C_raw : ndarray, shape (n_lags,)     -- unnormalized covariance vs lag
    C_norm : ndarray, shape (n_lags,)    -- C_raw / C_raw[0], so C_norm[0] == 1
    """
    if V.ndim == 2:
        V = V[np.newaxis, ...]  # add a realization axis
 
    n_real, n, n_times = V.shape
 
    if t is None:
        t = np.arange(n_times) * dt
 
    t0_idx_start = np.searchsorted(t, T0)
    max_lag_steps = int(round(max_lag / dt))
    t0_idx_end = n_times - max_lag_steps     # exclusive
    if t0_idx_end <= t0_idx_start:
        raise ValueError("Not enough time points: reduce max_lag or T0, "
                          "or simulate a longer trajectory.")
 
    if mean_mode == "population":
        mu = V.mean(axis=1)                     # (n_real, n_times)
        dev = V - mu[:, np.newaxis, :]
    elif mean_mode == "none":
        dev = V
    elif mean_mode == "temporal":
        # each neuron's own time-average over the analysis window [T0, T_end]
        mu_i = V[:, :, t0_idx_start:t0_idx_end + max_lag_steps].mean(axis=2)  # (n_real, n)
        dev = V - mu_i[:, :, np.newaxis]
    elif mean_mode == "temporal_global":
        # single scalar per realization: time-average pooled across ALL neurons
        mu_global = V[:, :, t0_idx_start:t0_idx_end + max_lag_steps].mean(axis=(1, 2))  # (n_real,)
        dev = V - mu_global[:, np.newaxis, np.newaxis]
    else:
        raise ValueError('mean_mode must be one of "population", "none", "temporal", "temporal_global"')
 
    lags_steps = np.arange(0, max_lag_steps + 1)
    C_raw = np.empty(len(lags_steps))
 
    for k, L in enumerate(lags_steps):
        a = dev[:, :, t0_idx_start:t0_idx_end]
        bshift = dev[:, :, t0_idx_start + L:t0_idx_end + L]
        # average over neurons (axis=1) -> (n_real, n_t0), then over t0 and realizations
        C_raw[k] = (a * bshift).mean(axis=1).mean()
 
    C_norm = C_raw / C_raw[0]
    lags = lags_steps * dt
    return lags, C_raw, C_norm




def compute_cross_correlation(V1: np.ndarray, V2: np.ndarray, dt: float, T0: float,
                               max_lag: float, t: np.ndarray | None = None,
                               mean_mode: str = "none", normalize_by: str = "zero_lag"):
    r"""
    Cross-correlation, as a function of LAG tau, between two trajectories of
    the SAME network (same J, same noise if any) started from two different
    initial conditions (see simulate_two_ic_trajectories / run_ensemble_two_ic).
    This mirrors compute_normalized_autocorrelation, but compares trajectory
    1 at t0 against trajectory 2 at t0+tau instead of comparing one
    trajectory against itself:

        Craw(tau) = < (1/N) sum_i v1_i(t0) v2_i(t0+tau) >_{t0, realizations}

    i.e. average v1_i(t0) * v2_i(t0+tau) across neurons, then average that
    over every reference time t0 in [T0, T_end - max_lag] as well as over
    realizations. `Craw` is then normalized according to `normalize_by`:

        "zero_lag" (default): divide by Craw(0) = <v1(t0) v2(t0)> -- your
        literal "divide by the tau=0 value" formula, so C(0) = 1 exactly by
        construction. NOTE: unlike autocorrelation (where C(0) = Var(X) is
        guaranteed by Cauchy-Schwarz to be the LARGEST possible covariance
        at any lag), a cross term <v1(t0)v2(t0)> between two DIFFERENT
        signals is just one particular cross-covariance value -- it is NOT
        guaranteed to be the largest across all lags. So this option can
        produce |C(tau)| > 1, sometimes substantially, if the zero-lag
        cross term happens to be small relative to the cross term at some
        other lag.

        "geometric_mean": divide by
            sqrt( <v1_i(t0)^2>_{t0,real} * <v2_i(t0)^2>_{t0,real} )
        instead. This IS Cauchy-Schwarz-bounded -- since |<v1(t0)
        v2(t0+tau)>| <= sqrt(<v1(t0)^2> <v2(t0+tau)^2>) always, and the two
        trajectories' variances are approximately stationary past the
        transient T0, this keeps C(tau) close to bounded in [-1, 1] at
        every lag (not just guaranteed at tau=0) -- the cross-correlation
        analogue of a Pearson correlation coefficient. With this option,
        C(0) is NOT necessarily exactly 1 (only guaranteed |C(0)| <= 1) --
        it reflects how correlated the two trajectories already are at t0,
        which is meaningful: it starts near 1 for a small
        ic2_perturbation_std and decreases as that perturbation grows.

    Parameters
    ----------
    V1, V2 : ndarray, shape (n_realizations, n, n_times) or (n, n_times)
        Must have matching shapes.
    dt : time step between successive samples in V1/V2's time axis
    T0 : transient time to discard; reference times t0 range over
         [T0, T_end - max_lag]
    max_lag : maximum lag (in the same time units as dt) to compute
    t : optional time array matching V1/V2's last axis; if provided, T0/
        max_lag are interpreted against actual times rather than assuming
        t starts at 0
    mean_mode : {"population", "none", "temporal", "temporal_global"} --
        same meaning as in compute_normalized_autocorrelation, applied
        separately to V1 and V2 (each centered using its own mean, if at
        all). Default "none" (no centering), matching the formula above.
    normalize_by : {"zero_lag", "geometric_mean"} -- see above. Default
        "zero_lag" (your literal formula).

    Returns
    -------
    lags : ndarray, shape (n_lags,)      -- lag values (time units)
    C_raw : ndarray, shape (n_lags,)     -- unnormalized cross-covariance vs lag
    C_norm : ndarray, shape (n_lags,)    -- C_raw normalized according to
        `normalize_by`. For "zero_lag", C_norm[0] == 1 exactly. For
        "geometric_mean", C_norm[0] is only guaranteed |C_norm[0]| <= 1.
    """
    if V1.shape != V2.shape:
        raise ValueError(f"V1 and V2 must have matching shapes, got {V1.shape} and {V2.shape}")

    if V1.ndim == 2:
        V1 = V1[np.newaxis, ...]
        V2 = V2[np.newaxis, ...]

    n_real, n, n_times = V1.shape

    if t is None:
        t = np.arange(n_times) * dt

    t0_idx_start = np.searchsorted(t, T0)
    max_lag_steps = int(round(max_lag / dt))
    t0_idx_end = n_times - max_lag_steps     # exclusive
    if t0_idx_end <= t0_idx_start:
        raise ValueError("Not enough time points: reduce max_lag or T0, "
                          "or simulate a longer trajectory.")

    def _deviation(V):
        if mean_mode == "population":
            mu = V.mean(axis=1)
            return V - mu[:, np.newaxis, :]
        elif mean_mode == "none":
            return V
        elif mean_mode == "temporal":
            mu_i = V[:, :, t0_idx_start:t0_idx_end + max_lag_steps].mean(axis=2)
            return V - mu_i[:, :, np.newaxis]
        elif mean_mode == "temporal_global":
            mu_g = V[:, :, t0_idx_start:t0_idx_end + max_lag_steps].mean(axis=(1, 2))
            return V - mu_g[:, np.newaxis, np.newaxis]
        else:
            raise ValueError('mean_mode must be one of "population", "none", "temporal", '
                              '"temporal_global"')

    dev1 = _deviation(V1)
    dev2 = _deviation(V2)

    lags_steps = np.arange(0, max_lag_steps + 1)
    C_raw = np.empty(len(lags_steps))

    for k, L in enumerate(lags_steps):
        a = dev1[:, :, t0_idx_start:t0_idx_end]              # v1 at t0
        bshift = dev2[:, :, t0_idx_start + L:t0_idx_end + L]  # v2 at t0 + tau
        # average over neurons (axis=1) -> (n_real, n_t0), then over t0 and realizations
        C_raw[k] = (a * bshift).mean(axis=1).mean()

    if normalize_by == "zero_lag":
        C_norm = C_raw / C_raw[0]
    elif normalize_by == "geometric_mean":
        var1_0 = (dev1[:, :, t0_idx_start:t0_idx_end] ** 2).mean(axis=1).mean()
        var2_0 = (dev2[:, :, t0_idx_start:t0_idx_end] ** 2).mean(axis=1).mean()
        denom = np.sqrt(var1_0 * var2_0)
        C_norm = C_raw / denom
    else:
        raise ValueError('normalize_by must be one of "zero_lag", "geometric_mean"')
    lags = lags_steps * dt
    return lags, C_raw, C_norm




def compute_trajectory_distance(V1: np.ndarray, V2: np.ndarray, mean_mode: str = "none"):
    r"""
    Mean squared distance between two trajectories of the SAME network,
    started from two different initial conditions, as a function of
    ABSOLUTE TIME t (not lag) -- i.e. how far apart v1(t) and v2(t) are at
    each instant:

        d(t) = < (v1_i(t) - v2_i(t))^2 >_i
             = G_vv^11(t) + G_vv^22(t) - 2 * G_vv^12(t)

    where G_vv^11(t) = <v1_i(t)^2>_i, G_vv^22(t) = <v2_i(t)^2>_i, and
    G_vv^12(t) = <v1_i(t) v2_i(t)>_i are all evaluated at the SAME time t
    (zero lag). This is a direct, intuitive sensitivity-to-initial-
    conditions diagnostic: d(t) grows if the trajectories diverge (e.g. in
    a chaotic regime) and stays small/shrinks if they stay close together
    or re-converge (e.g. a stable/ordered regime).

    If V1/V2 have a realization axis, d(t) is computed per realization and
    then averaged across realizations.

    Parameters
    ----------
    V1, V2 : ndarray, shape (n_realizations, n, n_times) or (n, n_times)
        Must have matching shapes.
    mean_mode : {"population", "none", "temporal", "temporal_global"} --
        same meaning as in compute_normalized_autocorrelation, applied
        separately to V1 and V2 (each centered using its own mean, if at
        all) before computing d(t). Default "none" (no centering).

    Returns
    -------
    d_raw : ndarray, shape (n_times,) -- d(t), averaged over realizations
    d_norm : ndarray, shape (n_times,) -- d(t) / d(t[0]), i.e. normalized by
        its own value at the first time point (the initial squared
        separation between the two trajectories, tied to
        ic2_perturbation_std). d_norm[0] == 1 by construction.
    """
    if V1.shape != V2.shape:
        raise ValueError(f"V1 and V2 must have matching shapes, got {V1.shape} and {V2.shape}")

    if V1.ndim == 2:
        V1 = V1[np.newaxis, ...]
        V2 = V2[np.newaxis, ...]

    def _deviation(V):
        if mean_mode == "population":
            mu = V.mean(axis=1)
            return V - mu[:, np.newaxis, :]
        elif mean_mode == "none":
            return V
        elif mean_mode == "temporal":
            mu_i = V.mean(axis=2)
            return V - mu_i[:, :, np.newaxis]
        elif mean_mode == "temporal_global":
            mu_g = V.mean(axis=(1, 2))
            return V - mu_g[:, np.newaxis, np.newaxis]
        else:
            raise ValueError('mean_mode must be one of "population", "none", "temporal", '
                              '"temporal_global"')

    dev1 = _deviation(V1)
    dev2 = _deviation(V2)

    # Computed as the mean of the squared difference DIRECTLY, rather than
    # via the algebraically-equivalent G11(t) + G22(t) - 2*G12(t) expansion.
    # Both forms are mathematically identical, but the expanded form
    # subtracts separately-computed, potentially large quantities and can
    # suffer catastrophic cancellation -- occasionally producing a small
    # NEGATIVE d(t) purely from floating-point round-off, even though a sum
    # of squares can never be negative in exact arithmetic. Computing the
    # difference first and squaring it avoids that entirely.
    d_t = ((dev1 - dev2) ** 2).mean(axis=1)   # (n_real, n_times)
    d_raw = d_t.mean(axis=0)                  # (n_times,) -- average over realizations
    d_norm = d_raw / d_raw[0]
    return d_raw, d_norm




def compute_lagged_trajectory_distance(V1: np.ndarray, V2: np.ndarray, s: float, dt: float,
                                        t: np.ndarray | None = None, mean_mode: str = "none"):
    r"""
    Generalization of compute_trajectory_distance to a FIXED shift s between
    the two trajectories' time indices:

        d(t, t+s) = < (v1_i(t) - v2_i(t+s))^2 >_i

    i.e. trajectory 1 at time t compared against trajectory 2 at time t+s,
    as a function of t (for a fixed s), normalized by its own value at t=0
    (i.e. d(0, s)):

        dbar(t, t+s) = d(t, t+s) / d(0, s)

    s=0 reduces to compute_trajectory_distance's d(t)/d(0).

    If V1/V2 have a realization axis, d(t, t+s) is computed per realization
    and then averaged across realizations.

    Parameters
    ----------
    V1, V2 : ndarray, shape (n_realizations, n, n_times) or (n, n_times)
        Must have matching shapes.
    s : the fixed time shift between the two trajectories (same units as t/dt)
    dt : time step between successive samples in V1/V2's time axis
    t : optional time array matching V1/V2's last axis; if given, the
        returned time axis is sliced from this instead of assumed to start
        at 0
    mean_mode : {"population", "none", "temporal", "temporal_global"} --
        same meaning as in compute_trajectory_distance. Default "none".

    Returns
    -------
    t_out : ndarray -- time axis for d_raw/d_norm (shorter than V1's full
        time axis by the number of samples corresponding to s)
    d_raw : ndarray -- d(t, t+s), averaged over realizations
    d_norm : ndarray -- d(t, t+s) / d(0, s); d_norm[0] == 1 by construction
    """
    if V1.shape != V2.shape:
        raise ValueError(f"V1 and V2 must have matching shapes, got {V1.shape} and {V2.shape}")

    if V1.ndim == 2:
        V1 = V1[np.newaxis, ...]
        V2 = V2[np.newaxis, ...]

    n_real, n, n_times = V1.shape
    s_steps = int(round(s / dt))
    valid_times = n_times - s_steps
    if valid_times <= 0:
        raise ValueError(f"s={s} is too large for this trajectory's length "
                          f"(would leave {valid_times} valid time points).")

    def _deviation(V):
        if mean_mode == "population":
            mu = V.mean(axis=1)
            return V - mu[:, np.newaxis, :]
        elif mean_mode == "none":
            return V
        elif mean_mode == "temporal":
            mu_i = V.mean(axis=2)
            return V - mu_i[:, :, np.newaxis]
        elif mean_mode == "temporal_global":
            mu_g = V.mean(axis=(1, 2))
            return V - mu_g[:, np.newaxis, np.newaxis]
        else:
            raise ValueError('mean_mode must be one of "population", "none", "temporal", '
                              '"temporal_global"')

    dev1 = _deviation(V1)
    dev2 = _deviation(V2)

    diff = dev1[:, :, :valid_times] - dev2[:, :, s_steps:s_steps + valid_times]
    d_t = (diff ** 2).mean(axis=1)             # (n_real, valid_times)
    d_raw = d_t.mean(axis=0)                   # (valid_times,)
    d_norm = d_raw / d_raw[0]

    if t is None:
        t_out = np.arange(valid_times) * dt
    else:
        t_out = np.asarray(t)[:valid_times]

    return t_out, d_raw, d_norm




def compute_variance_vs_time(V: np.ndarray, dt: float, t: np.ndarray | None = None,
                              mean_mode: str = "none"):
    """
    Diagnostic: track the instantaneous variance (zero-lag "C_raw(0)") as a
    function of time t0, WITHOUT any lag/averaging window. Use this to check
    whether a run has reached a stationary state before trusting a
    `compute_normalized_autocorrelation` curve computed over some [T0, T_end]
    window.
 
    - If this variance is roughly FLAT over your intended [T0, T_end] window,
      the run is stationary there and the autocorrelation decay time is a
      well-posed quantity.
    - If this variance is still visibly DECAYING (typically toward ~0) over
      that window, the network is still relaxing toward a fixed point
      (e.g. a sub-critical run with no noise settling to silence) rather
      than fluctuating around a steady state -- in that case, any
      "autocorrelation" computed over that window is dominated by the
      transient, not a genuine steady-state correlation time.
 
    Parameters
    ----------
    V : ndarray, shape (n_realizations, n, n_times) or (n, n_times)
    dt : time step between successive samples in V's time axis
    t : optional time array matching V's last axis
    mean_mode : {"population", "none", "temporal", "temporal_global"} -- same meaning as in
        compute_normalized_autocorrelation; "population" (default) computes
        the cross-sectional variance across neurons at each t, averaged over
        realizations.
 
    Returns
    -------
    t : ndarray, shape (n_times,)
    variance : ndarray, shape (n_times,) -- instantaneous variance at each
        time, averaged over realizations (and, for "temporal" mode, using
        each neuron's full-trajectory time-average as its reference level)
    """
    if V.ndim == 2:
        V = V[np.newaxis, ...]
 
    n_real, n, n_times = V.shape
    if t is None:
        t = np.arange(n_times) * dt
 
    if mean_mode == "population":
        mu = V.mean(axis=1)                      # (n_real, n_times)
        dev = V - mu[:, np.newaxis, :]
    elif mean_mode == "none":
        dev = V
    elif mean_mode == "temporal":
        mu_i = V.mean(axis=2)                     # (n_real, n) -- full-trajectory time-average
        dev = V - mu_i[:, :, np.newaxis]
    elif mean_mode == "temporal_global":
        mu_global = V.mean(axis=(1, 2))            # (n_real,) -- pooled across all neurons & time
        dev = V - mu_global[:, np.newaxis, np.newaxis]
    else:
        raise ValueError('mean_mode must be one of "population", "none", "temporal", "temporal_global"')
 
    variance = (dev ** 2).mean(axis=1)             # (n_real, n_times) -- avg over neurons
    variance = variance.mean(axis=0)               # (n_times,) -- avg over realizations
    return t, variance
 
 


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def export_ensemble_to_csv(t, V, W, Js, b, tau_w, sigma_J, noise_std,
                            output_prefix="network_run", output_dir="."):
    """
    Write the full ensemble to a set of CSV files:
 
      {output_prefix}_timeseries.csv
          Long-format table with columns: realization, neuron, t, v, w
          i.e. one row per (realization, neuron, time) triple.
 
      {output_prefix}_coupling.csv
          Long-format table with columns: realization, i, j, J
          i.e. one row per (realization, i, j) triple giving J[i,j] for
          that realization.
 
      {output_prefix}_params.csv
          Single-row table with columns: b, tau_w, sigma_J, noise_std
 
    Parameters
    ----------
    t : ndarray, shape (n_times,)
    V, W : ndarray, shape (n_realizations, n, n_times)
    Js : list of ndarray, each shape (n, n) -- one coupling matrix per realization
    b, tau_w, sigma_J, noise_std : the scalar parameters used for the run
    output_prefix : filename prefix for the three CSVs
    output_dir : directory to write the CSVs into
 
    Returns
    -------
    dict with keys 'timeseries', 'coupling', 'params' giving the full paths
    written.
 
    Note
    ----
    The timeseries file has n_realizations * n * n_times rows, and the
    coupling file has n_realizations * n * n rows -- for large ensembles
    (e.g. 100 realizations x 100 neurons x 400 time points = 4,000,000 rows)
    these files can get large (hundreds of MB). Reduce n_realizations, n, or
    the time resolution if the resulting files are unwieldy, or ask for a
    compressed (.csv.gz) version instead.
    """
    import os
    import pandas as pd
 
    os.makedirs(output_dir, exist_ok=True)
    n_realizations, n, n_times = V.shape
    t = np.asarray(t)
 
    # --- time series: realization, neuron, t, v, w ------------------------
    real_idx = np.repeat(np.arange(n_realizations), n * n_times)
    neuron_idx = np.tile(np.repeat(np.arange(n), n_times), n_realizations)
    t_col = np.tile(t, n_realizations * n)
    v_col = V.reshape(-1)
    w_col = W.reshape(-1)
 
    ts_df = pd.DataFrame({
        "realization": real_idx,
        "neuron": neuron_idx,
        "t": t_col,
        "v": v_col,
        "w": w_col,
    })
    ts_path = os.path.join(output_dir, f"{output_prefix}_timeseries.csv")
    ts_df.to_csv(ts_path, index=False)
 
    # --- coupling matrices: realization, i, j, J ---------------------------
    rows = []
    for s, J in enumerate(Js):
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        rows.append(pd.DataFrame({
            "realization": s,
            "i": ii.reshape(-1),
            "j": jj.reshape(-1),
            "J": J.reshape(-1),
        }))
    J_df = pd.concat(rows, ignore_index=True)
    J_path = os.path.join(output_dir, f"{output_prefix}_coupling.csv")
    J_df.to_csv(J_path, index=False)
 
    # --- scalar run parameters ---------------------------------------------
    params_df = pd.DataFrame([{
        "b": b,
        "tau_w": tau_w,
        "sigma_J": sigma_J,
        "noise_std": noise_std,
    }])
    params_path = os.path.join(output_dir, f"{output_prefix}_params.csv")
    params_df.to_csv(params_path, index=False)
 
    return {"timeseries": ts_path, "coupling": J_path, "params": params_path}




def export_autocorrelation_to_csv(lags, C_raw, C_norm, tau_w, sigma_J,
                                   output_prefix="sweep_run", output_dir="."):
    """
    Write the (trajectory 1) autocorrelation curve (from
    compute_normalized_autocorrelation) to a CSV with columns:
    lag, autocorr_raw, autocorr_norm.

    Parameters
    ----------
    lags : ndarray, shape (n_lags,)
    C_raw : ndarray, shape (n_lags,) -- unnormalized autocovariance vs lag
    C_norm : ndarray, shape (n_lags,) -- normalized autocorrelation vs lag
        (C_norm[0] == 1 by construction)
    tau_w, sigma_J : this combination's parameters (written into the filename)
    output_prefix, output_dir : as in export_ensemble_to_csv

    Returns
    -------
    path to the written CSV
    """
    import os
    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame({
        "lag": np.asarray(lags),
        "autocorr_raw": np.asarray(C_raw),
        "autocorr_norm": np.asarray(C_norm),
    })
    path = os.path.join(output_dir, f"{output_prefix}_sgJ={sigma_J}_tauw={tau_w}_autocorr.csv")
    df.to_csv(path, index=False)
    return path




def export_trajectory_distance_to_csv(t, d_raw, d_norm, tau_w, sigma_J,
                                       output_prefix="sweep_run", output_dir="."):
    """
    Write the trajectory-distance curve (from compute_trajectory_distance)
    to a CSV with columns: t, distance_raw, distance_norm.

    Parameters
    ----------
    t : ndarray, shape (n_times,)
    d_raw : ndarray, shape (n_times,) -- d(t), realization-averaged
    d_norm : ndarray, shape (n_times,) -- d(t) / d(t[0])
    tau_w, sigma_J : this combination's parameters (written into the filename)
    output_prefix, output_dir : as in export_ensemble_to_csv

    Returns
    -------
    path to the written CSV
    """
    import os
    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame({
        "t": np.asarray(t),
        "distance_raw": np.asarray(d_raw),
        "distance_norm": np.asarray(d_norm),
    })
    path = os.path.join(output_dir, f"{output_prefix}_sgJ={sigma_J}_tauw={tau_w}_distance.csv")
    df.to_csv(path, index=False)
    return path




def export_parameter_sweep_to_csv(results, b, noise_std, output_prefix="sweep_run",
                                   output_dir="."):
    """
    Export CSVs for EVERY (sigma_J, tau_w) combination in `results` -- as
    returned by `run_parameter_sweep` / `compare_parameter_sweep` -- reusing
    the already-computed t/V/W/Js for each combination. Does NOT re-run any
    simulation.

    Writes one set of three CSVs (timeseries / coupling / params) per
    parameter combination, with the combination's own sigma_J and tau_w
    baked into both the filename and the params CSV. If `results` also has
    autocorrelation data ('lags', 'C_raw', 'C_norm'), trajectory-distance
    data ('d_t', 'd_raw', 'd_norm'), and/or lagged trajectory-distance data
    ('lagged_distance', keyed by each s), the corresponding additional CSVs
    are written too -- everything `plot_parameter_sweep` needs to recreate
    the full figure WITHOUT re-simulating (see `load_parameter_sweep_from_csv`).

    Parameters
    ----------
    results : list of dicts, as returned by run_parameter_sweep (each must
        have keys 'sigma_J', 'tau_w', 't', 'V', 'W', 'Js'; 'lags', 'C_raw',
        'C_norm', 'd_t', 'd_raw', 'd_norm', and 'lagged_distance' are used
        if present)
    b, noise_std : the scalar parameters used for the whole sweep (these are
        constant across all combinations in `results`; sigma_J and tau_w
        vary per combination and are taken from each result automatically)
    output_prefix : filename prefix, shared across all combinations (the
        sigma_J/tau_w values are appended automatically to keep filenames
        unique)
    output_dir : directory to write all the CSVs into

    Returns
    -------
    list of dicts, one per (sigma_J, tau_w) combination, each with keys
    'sigma_J', 'tau_w', 'paths' (the dict returned by export_ensemble_to_csv
    for that combination), 'autocorr_path', 'distance_path', and
    'lagged_distance_paths' (each only present if the corresponding data was
    found in that result)
    """
    all_paths = []
    for r in results:
        paths = export_ensemble_to_csv(
            r["t"], r["V"], r["W"], r["Js"], b=b, tau_w=r["tau_w"], sigma_J=r["sigma_J"],
            noise_std=noise_std,
            output_prefix=f"{output_prefix}_sgJ={r['sigma_J']}_tauw={r['tau_w']}",
            output_dir=output_dir,
        )
        entry = {"sigma_J": r["sigma_J"], "tau_w": r["tau_w"], "paths": paths}

        if "lags" in r and "C_raw" in r and "C_norm" in r:
            autocorr_path = export_autocorrelation_to_csv(
                r["lags"], r["C_raw"], r["C_norm"],
                tau_w=r["tau_w"], sigma_J=r["sigma_J"],
                output_prefix=output_prefix, output_dir=output_dir,
            )
            entry["autocorr_path"] = autocorr_path

        if "d_t" in r and "d_raw" in r and "d_norm" in r:
            d_path = export_trajectory_distance_to_csv(
                r["d_t"], r["d_raw"], r["d_norm"],
                tau_w=r["tau_w"], sigma_J=r["sigma_J"],
                output_prefix=output_prefix, output_dir=output_dir,
            )
            entry["distance_path"] = d_path

        if "lagged_distance" in r:
            lagged_paths = {}
            for s, ld in r["lagged_distance"].items():
                lagged_paths[s] = export_trajectory_distance_to_csv(
                    ld["t"], ld["d_raw"], ld["d_norm"],
                    tau_w=r["tau_w"], sigma_J=r["sigma_J"],
                    output_prefix=f"{output_prefix}_s={s}", output_dir=output_dir,
                )
            entry["lagged_distance_paths"] = lagged_paths

        all_paths.append(entry)
    return all_paths




# ---------------------------------------------------------------------------
# Full parameter sweep: simulate + compute (NO plotting)
# ---------------------------------------------------------------------------

def run_parameter_sweep(param_list, n, T, T0, max_lag, b=0.8,
                         v0=0.0, v0_std=0.0, external_input=0.0,
                         noise_std=0.0, n_realizations=10,
                         mean_mode="population", d_mean_mode=None,
                         s_list=(0.0,),
                         dt=1.0, base_seed=0,
                         ic2_perturbation_std=0.05,
                         realization_index=0, verbose=True, alpha=0.0, beta=0.0, gamma=0.0):
    r"""
    Run the ensemble simulation and all the correlation/distance
    computations for each (sigma_J, tau_w) pair in `param_list` -- this is
    the PURE COMPUTATION half of what used to be `compare_parameter_sweep`
    (no plotting, no matplotlib figure). Use this (together with
    `export_parameter_sweep_to_csv`) when you want to simulate once and
    save everything to disk, then separately experiment with plot
    formatting via `plot_parameter_sweep` / `load_parameter_sweep_from_csv`
    without re-running the (expensive) simulation each time.

    Parameters
    ----------
    param_list : list of (sigma_J, tau_w) tuples
        e.g. [(0.5, 1.0), (2.0, 1.0), (0.5, 0.1)]
    n, T, T0, max_lag, b, v0, v0_std, external_input, noise_std,
    n_realizations, dt, base_seed : passed through to run_ensemble_two_ic /
        compute_normalized_autocorrelation / compute_trajectory_distance /
        compute_lagged_trajectory_distance for every (sigma_J, tau_w) pair
        (same values used for all of them); T0/max_lag are only used by the
        autocorrelation computation (the trajectory-distance computations
        use the full time range instead, since d(t) and d(t,t+s) are not
        lag-averaged quantities)
    mean_mode : mean_mode used for the AUTOCORRELATION (passed to
        compute_normalized_autocorrelation). Default "population".
    d_mean_mode : mean_mode used for the TRAJECTORY-DISTANCE computations
        (passed to compute_trajectory_distance / compute_lagged_trajectory_distance)
        -- can be set independently of `mean_mode`. If None (default), falls
        back to whatever `mean_mode` is set to.
    s_list : list/tuple of shift values s (same time units as dt) to compute
        dbar(t,t+s) for, one entry in `results[i]['lagged_distance']` per s.
        Default (0.0,).
    ic2_perturbation_std : how different the SECOND initial condition is
        from the first, per neuron (see simulate_two_ic_trajectories).
        Default 0.05.
    realization_index : stored in each result for plot_parameter_sweep to
        use later (which realization's individual-neuron traces to plot);
        does not affect any computation here. Default 0.
    verbose : passed through to run_ensemble_two_ic (progress printouts).

    Returns
    -------
    results : list of dicts, one per (sigma_J, tau_w), with keys
        'sigma_J', 'tau_w', 't', 'V', 'W', 'Js' (trajectory 1, i.e. the
        "main" run used for the response/autocorrelation panels and CSV
        export), 'lags', 'C_raw', 'C_norm' (trajectory 1's own
        autocorrelation, G_vv^11), 'V2', 'W2' (trajectory 2, the
        perturbed-IC run), 'd_t' (time array for dbar(t,t)), 'd_raw'
        (= d(t)), 'd_norm' (= dbar(t,t)), 'lagged_distance' -- a dict keyed
        by each s in `s_list`, each value itself a dict with keys 't',
        'd_raw', 'd_norm' (= dbar(t,t+s)) for that shift, and
        'realization_index' (just echoing the argument, for
        plot_parameter_sweep's convenience)
    """
    resolved_d_mean_mode = d_mean_mode if d_mean_mode is not None else mean_mode

    results = []
    for i, (sigma_J, tau_w) in enumerate(param_list):
        t, V, W, V2, W2, Js = run_ensemble_two_ic(
            n_realizations=n_realizations, n=n, v0=v0, v0_std=v0_std,
            ic2_perturbation_std=ic2_perturbation_std,
            external_input=external_input, sigma_J=sigma_J, tau_w=tau_w,
            T=T, b=b, noise_std=noise_std, dt=dt,
            base_seed=base_seed + i * 1000, verbose=verbose, alpha=alpha, beta=beta, gamma=gamma
        )
        lags, C_raw, C_norm = compute_normalized_autocorrelation(
            V, dt=dt, T0=T0, max_lag=max_lag, t=t, mean_mode=mean_mode
        )
        d_raw, d_norm = compute_trajectory_distance(V, V2, mean_mode=resolved_d_mean_mode)

        lagged_distance = {}
        for s in s_list:
            t_s, d_raw_s, d_norm_s = compute_lagged_trajectory_distance(
                V, V2, s=s, dt=dt, t=t, mean_mode=resolved_d_mean_mode
            )
            lagged_distance[s] = {"t": t_s, "d_raw": d_raw_s, "d_norm": d_norm_s}

        results.append({
            "sigma_J": sigma_J, "tau_w": tau_w, "t": t, "V": V, "W": W, "Js": Js,
            "lags": lags, "C_raw": C_raw, "C_norm": C_norm,
            "V2": V2, "W2": W2,
            "d_t": t, "d_raw": d_raw, "d_norm": d_norm,
            "lagged_distance": lagged_distance,
            "realization_index": realization_index,
        })

    return results




# ---------------------------------------------------------------------------
# Example: run the sweep and save everything to CSV
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    print(f"Output files will be written to: {os.getcwd()}")

    # --- parameters -------------------------------------------------------
    n = 500
    b = 0.8
    v0 = 0.0          # mean of the initial condition
    v0_std = 0.0      # random IC: v_i(0) ~ Normal(v0, v0_std) per neuron
    external_input = 0.1
    tau_w = 0.5
    param_list = [(1.7, tau_w), (2.1, tau_w), (2.5, tau_w)]
    noise_std = 0.001
    T = 401.0
    T0 = 300.0        # transient cutoff for the autocorrelation
    max_lag = 100
    n_realizations = 1   # NOTE: reduced from 100 for a quick demo run;
                          # bump this back up to 100 to match your original
                          # setup (will take substantially longer).
    alpha = 0.0
    beta = 0.0
    gamma = 0.0
    ic2_perturbation_std = 0.01   # how different the 2nd initial condition is, per neuron
    mean_mode = "none"      # mean_mode for the AUTOCORRELATION computation
    d_mean_mode = "none"    # mean_mode for the TRAJECTORY-DISTANCE computations (set independently)
    s_list = (3.0, 10.0)   # shift value(s) s to compute dbar(t,t+s) for -- each
                        # value gets its own set of columns/CSVs, and later
                        # its own panel in plot_parameter_sweep

    # output_prefix/output_dir MUST match what you pass to
    # load_parameter_sweep_from_csv in network_sde_plot.py afterward
    output_prefix = fr"run_noise={noise_std}_reals={n_realizations}_nlvAlpha={alpha}_nlwBeta={beta}_nlvGamma={gamma}"
    output_dir = r"C:\Users\AlirezaGharahi\OneDrive - University of Lethbridge\Desktop\New folder (5)\Current\Simulations"

    print("Running parameter sweep (simulation + analysis, no plotting)...")
    results = run_parameter_sweep(
        param_list=param_list,
        n=n, T=T, T0=T0, max_lag=max_lag, b=b,
        v0=v0, v0_std=v0_std, external_input=external_input, noise_std=noise_std,
        n_realizations=n_realizations, mean_mode=mean_mode, d_mean_mode=d_mean_mode,
        s_list=s_list, base_seed=12, ic2_perturbation_std=ic2_perturbation_std,
        verbose=True, alpha=alpha, beta=beta, gamma=gamma
    )

    csv_paths = export_parameter_sweep_to_csv(
        results, b=b, noise_std=noise_std,
        output_prefix=output_prefix, output_dir=output_dir,
    )
    print("Saved CSVs:", csv_paths)
    print("\nDone. Use network_sde_plot.py (with the SAME param_list, s_list, "
          "output_prefix, output_dir above) to load and plot this data.")
