"""
network_sde_plot.py
====================

LOADING + PLOTTING half of the sparse E-I network toolkit.

This file reads the CSVs written by `network_sde_simulate.py`
(`run_parameter_sweep` + `export_parameter_sweep_to_csv`) and produces the
combined multi-panel figure -- WITHOUT re-running any simulation. Use this
to experiment with different plot formatting (fonts, spline smoothing,
axis limits, which shift values s to show, etc.) as many times as you like,
cheaply, once the (slow) simulation has been run once.

Typical workflow
-----------------
1. Run `network_sde_simulate.py` once to simulate and save CSVs.
2. Run this file (or call `load_parameter_sweep_from_csv` +
   `plot_parameter_sweep` from your own script) as many times as you like,
   editing only plot-formatting parameters, to iterate on the figure
   without re-simulating.

IMPORTANT: `param_list`, `s_list`, `output_prefix`, and `output_dir` below
MUST match what was used in `network_sde_simulate.py` when the CSVs were
written, so the right files can be found.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.interpolate import make_interp_spline


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_variance_vs_time(t, variance, T0=None, max_lag=None, ax=None, title=None,
                           label_fontsize=16, title_fontsize=16, tick_fontsize=16,
                           legend_fontsize=16):
    """
    Plot the diagnostic variance-vs-time curve from compute_variance_vs_time.
    If T0 and max_lag are given, shades the [T0, T_end - max_lag] window that
    compute_normalized_autocorrelation would actually use, so you can see at
    a glance whether the variance is flat (stationary) across that window.

    label_fontsize, title_fontsize, tick_fontsize, legend_fontsize : font
        sizes for the axis labels, title, tick labels, and legend text
        respectively. Pass None for any of them to leave that element at
        matplotlib's default rcParams size instead of overriding it.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(t, variance)
    ax.set_xlabel("t", fontsize=label_fontsize)
    ax.set_ylabel("instantaneous variance", fontsize=label_fontsize)
    ax.set_title(title or "Stationarity check: variance vs. time", fontsize=title_fontsize)
    if tick_fontsize is not None:
        ax.tick_params(axis="both", labelsize=tick_fontsize)

    if T0 is not None and max_lag is not None:
        t_end = t[-1] - max_lag
        ax.axvspan(T0, t_end, color="tab:orange", alpha=0.15,
                   label="analysis window used by\ncompute_normalized_autocorrelation")
        ax.legend(fontsize=legend_fontsize)

    return ax





def population_mean_trace(V: np.ndarray) -> np.ndarray:
    """
    mu(t) averaged over neurons and, if V has a realization axis, also
    averaged over realizations.

    V shape (n, n_times) -> returns (n_times,)
    V shape (n_real, n, n_times) -> returns (n_times,)
    """
    if V.ndim == 2:
        return V.mean(axis=0)
    elif V.ndim == 3:
        return V.mean(axis=(0, 1))
    else:
        raise ValueError("V must have 2 or 3 dimensions")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------



def _spline_curve(x, y, order=3, points_per_gap=10):
    """
    Return a denser (x_fine, y_fine) pair that passes exactly through the
    original (x, y) points, connected by a spline of the given polynomial
    `order` (3 = cubic, the usual choice) instead of straight line segments.
 
    This does NOT alter the data values -- it only changes how the line is
    drawn between them. Falls back to the raw (unsmoothed) line if there
    aren't enough points to support the requested spline order.
    """
    if order is None or order < 2:
        return x, y
 
    n = len(x)
    k = min(order, n - 1)  # make_interp_spline needs k <= n-1
    if k < 2:
        return x, y  # not enough points for a curved spline; draw straight lines
 
    x = np.asarray(x)
    y = np.asarray(y)
 
    # x must be strictly increasing for make_interp_spline
    order_idx = np.argsort(x)
    x_sorted = x[order_idx]
    y_sorted = y[order_idx]
 
    spline = make_interp_spline(x_sorted, y_sorted, k=k)
    x_fine = np.linspace(x_sorted[0], x_sorted[-1], n * points_per_gap)
    y_fine = spline(x_fine)
    return x_fine, y_fine
 
 


def plot_single_traces(t, V, neuron_indices, realization_index=0, ax=None, title=None,
                        t_min=None, t_max=None, spline_order=None,
                        label_fontsize=16, title_fontsize=16, tick_fontsize=16,
                        legend_fontsize=16):
    """
    Plot v_i(t) for a chosen set of neurons from one realization.

    V can be (n, n_times) or (n_realizations, n, n_times).

    t_min, t_max : optional
        Restrict the plotted (and y-autoscaled) window to t in [t_min, t_max].
        Either can be omitted to leave that side unbounded.
    spline_order : optional int
        If given, draw the line connecting the data points as a polynomial
        spline of this order (e.g. 3 for cubic) instead of straight line
        segments. This does NOT change the data values, only how the line
        is drawn between them. Leave as None (default) for ordinary
        straight-line-segment plotting.
    label_fontsize, title_fontsize, tick_fontsize, legend_fontsize : font
        sizes for the axis labels, title, tick labels, and legend text
        respectively. Pass None for any of them to leave that element at
        matplotlib's default rcParams size instead of overriding it.
    """
    if V.ndim == 3:
        V = V[realization_index]

    t = np.asarray(t)
    mask = np.ones_like(t, dtype=bool)
    if t_min is not None:
        mask &= (t >= t_min)
    if t_max is not None:
        mask &= (t <= t_max)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    for i in neuron_indices:
        y = V[i][mask]
        x_plot, y_plot = _spline_curve(t[mask], y, order=spline_order)
        ax.plot(x_plot, y_plot, label=f"neuron {i}")

    ax.set_xlabel("t", fontsize=label_fontsize)
    ax.set_ylabel(r"$v_i(t)$", fontsize=label_fontsize)
    ax.set_title(title or "Single-neuron responses", fontsize=title_fontsize)
    if tick_fontsize is not None:
        ax.tick_params(axis="both", labelsize=tick_fontsize)
    ax.legend(fontsize=legend_fontsize)
    return ax

 


def plot_mean_trace(t, V, ax=None, title=None, t_min=None, t_max=None, spline_order=None, label=None,
                     label_fontsize=16, title_fontsize=16, tick_fontsize=16, legend_fontsize=16):
    """
    Plot the population mean mu(t) = (1/N) sum_i v_i(t), averaged over
    realizations too if V has a realization axis.

    t_min, t_max : optional
        Restrict the plotted (and y-autoscaled) window to t in [t_min, t_max].
        Either can be omitted to leave that side unbounded.
    spline_order : optional int
        If given, draw the line connecting the data points as a polynomial
        spline of this order (e.g. 3 for cubic) instead of straight line
        segments. Does NOT change the data values.
    label_fontsize, title_fontsize, tick_fontsize, legend_fontsize : font
        sizes for the axis labels, title, tick labels, and legend text
        respectively. Pass None for any of them to leave that element at
        matplotlib's default rcParams size instead of overriding it.
    """
    mu_t = population_mean_trace(V)

    t = np.asarray(t)
    mask = np.ones_like(t, dtype=bool)
    if t_min is not None:
        mask &= (t >= t_min)
    if t_max is not None:
        mask &= (t <= t_max)

    x_plot, y_plot = _spline_curve(t[mask], mu_t[mask], order=spline_order)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(x_plot, y_plot, label=label)
    ax.set_xlabel("t", fontsize=label_fontsize)
    ax.set_ylabel(r"$\langle v_{i}(t) \rangle$", fontsize=label_fontsize)
    ax.set_title(title or "Population mean response", fontsize=title_fontsize)
    if tick_fontsize is not None:
        ax.tick_params(axis="both", labelsize=tick_fontsize)
    if label is not None:
        ax.legend(fontsize=legend_fontsize)
    return ax

 


def plot_autocorrelation(lags, C_norm, ax=None, title=None, tau_min=None, tau_max=None,
                          spline_order=None, label=None,
                          label_fontsize=16, title_fontsize=16, tick_fontsize=16,
                          legend_fontsize=16):
    """
    tau_min, tau_max : optional
        Restrict the plotted (and y-autoscaled) window to lag in
        [tau_min, tau_max]. Either can be omitted to leave that side
        unbounded.
    spline_order : optional int
        If given, draw the line connecting the data points as a polynomial
        spline of this order (e.g. 3 for cubic) instead of straight line
        segments. Does NOT change the data values.
    label_fontsize, title_fontsize, tick_fontsize, legend_fontsize : font
        sizes for the axis labels, title, tick labels, and legend text
        respectively. Pass None for any of them to leave that element at
        matplotlib's default rcParams size instead of overriding it.
    """
    lags = np.asarray(lags)
    C_norm = np.asarray(C_norm)
    mask = np.ones_like(lags, dtype=bool)
    if tau_min is not None:
        mask &= (lags >= tau_min)
    if tau_max is not None:
        mask &= (lags <= tau_max)

    x_plot, y_plot = _spline_curve(lags[mask], C_norm[mask], order=spline_order)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(x_plot, y_plot, label=label)
    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_xlabel(r"$\tau$", fontsize=label_fontsize)
    ax.set_ylabel(r"$\bar{G}_{vv}(\tau)$", fontsize=label_fontsize)
    ax.set_title(title or "Normalized autocorrelation", fontsize=title_fontsize)
    if tick_fontsize is not None:
        ax.tick_params(axis="both", labelsize=tick_fontsize)
    if label is not None:
        ax.legend(fontsize=legend_fontsize)
    return ax




def plot_cross_correlation(lags, C_norm, ax=None, title=None, tau_min=None, tau_max=None,
                            spline_order=None, label=None,
                            label_fontsize=16, title_fontsize=16, tick_fontsize=16,
                            legend_fontsize=16):
    r"""
    Plot the normalized cross-correlation curve $\bar{G}_{vv}^{12}(\tau)$
    from compute_cross_correlation (cross-correlation, as a function of LAG
    tau, between two trajectories of the same network started from two
    different initial conditions). Mirrors plot_autocorrelation exactly,
    but for the cross-trajectory quantity.

    lags : ndarray, shape (n_lags,) -- lag values, as returned by
        compute_cross_correlation.
    C_norm : ndarray, shape (n_lags,) -- the normalized cross-correlation
        curve (C_norm[0] == 1 by construction).
    tau_min, tau_max : optional
        Restrict the plotted (and y-autoscaled) window to lag in
        [tau_min, tau_max].
    spline_order : optional int
        If given, draw the line as a polynomial spline of this order (e.g.
        3 for cubic) instead of straight line segments. Does NOT change the
        data values.
    label_fontsize, title_fontsize, tick_fontsize, legend_fontsize : font
        sizes for the axis labels, title, tick labels, and legend text
        respectively. Pass None for any of them to leave that element at
        matplotlib's default rcParams size instead of overriding it.
    """
    lags = np.asarray(lags)
    C_norm = np.asarray(C_norm)
    mask = np.ones_like(lags, dtype=bool)
    if tau_min is not None:
        mask &= (lags >= tau_min)
    if tau_max is not None:
        mask &= (lags <= tau_max)
    # exclude any NaN/inf samples (e.g. a zero-lag cross-covariance that
    # happens to be ~0, making the normalization ill-defined) -- the spline
    # fitter can't handle these, so just skip them rather than crashing.
    mask &= np.isfinite(C_norm)

    x_plot, y_plot = _spline_curve(lags[mask], C_norm[mask], order=spline_order)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(x_plot, y_plot, label=label)
    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_xlabel(r"$\tau$", fontsize=label_fontsize)
    ax.set_ylabel(r"$\bar{G}_{vv}^{12}(\tau)$", fontsize=label_fontsize)
    ax.set_title(title or "Cross-correlation between two initial conditions", fontsize=title_fontsize)
    if tick_fontsize is not None:
        ax.tick_params(axis="both", labelsize=tick_fontsize)
    if label is not None:
        ax.legend(fontsize=legend_fontsize)
    return ax




def plot_trajectory_distance(t, d, ax=None, title=None, t_min=None, t_max=None,
                              spline_order=None, label=None, normalized=False,
                              label_fontsize=16, title_fontsize=16, tick_fontsize=16,
                              legend_fontsize=16):
    r"""
    Plot the trajectory-distance curve d(t) from compute_trajectory_distance
    (mean squared distance between two trajectories of the same network,
    started from two different initial conditions, as a function of
    absolute time t).

    t : ndarray, shape (n_times,) -- actual time values.
    d : ndarray, shape (n_times,) -- d_raw or d_norm from
        compute_trajectory_distance.
    normalized : bool -- if True, labels the y-axis as the normalized
        quantity d(t)/d(0); if False (default), labels it as the raw d(t).
    t_min, t_max : optional
        Restrict the plotted (and y-autoscaled) window to t in [t_min, t_max].
    spline_order : optional int
        If given, draw the line as a polynomial spline of this order (e.g.
        3 for cubic) instead of straight line segments. Does NOT change the
        data values.
    label_fontsize, title_fontsize, tick_fontsize, legend_fontsize : font
        sizes for the axis labels, title, tick labels, and legend text
        respectively. Pass None for any of them to leave that element at
        matplotlib's default rcParams size instead of overriding it.
    """
    t = np.asarray(t)
    d = np.asarray(d)
    mask = np.ones_like(t, dtype=bool)
    if t_min is not None:
        mask &= (t >= t_min)
    if t_max is not None:
        mask &= (t <= t_max)

    x_plot, y_plot = _spline_curve(t[mask], d[mask], order=spline_order)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(x_plot, y_plot, label=label)
    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_xlabel("t", fontsize=label_fontsize)
    if normalized:
        ax.set_ylabel(r"$d(t)/d(0)$", fontsize=label_fontsize)
        ax.set_title(title or "Normalized trajectory distance", fontsize=title_fontsize)
    else:
        ax.set_ylabel(r"$d(t)$", fontsize=label_fontsize)
        ax.set_title(title or "Trajectory distance", fontsize=title_fontsize)
    if tick_fontsize is not None:
        ax.tick_params(axis="both", labelsize=tick_fontsize)
    if label is not None:
        ax.legend(fontsize=legend_fontsize)
    return ax


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------
 


# ---------------------------------------------------------------------------
# Load simulated data from CSV, and plot the full combined figure
# ---------------------------------------------------------------------------

def load_parameter_sweep_from_csv(param_list, output_prefix="sweep_run", output_dir=".",
                                   s_list=None):
    r"""
    Read back the CSVs written by `export_parameter_sweep_to_csv` and
    reconstruct a `results` list with the SAME structure that
    `plot_parameter_sweep` expects -- i.e. this is the "load" half of a
    simulate-once / plot-many-times workflow: run the (expensive) simulation
    and export once with run_parameter_sweep + export_parameter_sweep_to_csv,
    then call this function as many times as you like (cheaply, no
    re-simulation) to reload the data and experiment with different
    plot_parameter_sweep formatting options.

    NOTE: trajectory 2 (the perturbed-IC run) is NOT reloaded, since it
    isn't written to CSV by export_parameter_sweep_to_csv (the autocorrelation
    and distance curves derived from it are already saved and reloaded
    directly) -- plot_parameter_sweep never needs V2/W2 itself, only the
    precomputed curves, so this keeps the CSV footprint and reload time
    down. The returned dicts have 'V2'/'W2' set to None as a result; don't
    rely on them being present when working with loaded results.

    Parameters
    ----------
    param_list : list of (sigma_J, tau_w) tuples -- MUST match what was
        passed to run_parameter_sweep/compare_parameter_sweep when the CSVs
        were written (same values, same order doesn't matter but the set
        of (sigma_J, tau_w) pairs must match, since it's used to find the
        right files)
    output_prefix, output_dir : must match what was passed to
        export_parameter_sweep_to_csv when writing the files
    s_list : list/tuple of shift values s whose lagged-distance CSVs should
        be loaded (must match what was used when writing them). If None
        (default), automatically discovers every "*_s=<value>_sgJ=..."
        distance CSV present for each (sigma_J, tau_w) in the output
        directory.

    Returns
    -------
    results : list of dicts, one per (sigma_J, tau_w) in `param_list`, with
        the same keys as run_parameter_sweep's output (V2/W2 are None; see
        note above)
    """
    import glob
    import os
    import re
    import pandas as pd

    def _check_exists(path, output_dir):
        """Raise a clear, actionable error (instead of a bare pandas
        FileNotFoundError) if `path` doesn't exist, listing what similarly-
        named files ARE present in `output_dir` to help spot the mismatch."""
        if os.path.exists(path):
            return
        nearby = sorted(os.listdir(output_dir)) if os.path.isdir(output_dir) else []
        nearby_csvs = [f for f in nearby if f.lower().endswith(".csv")]
        preview = "\n  ".join(nearby_csvs[:15]) if nearby_csvs else "(no CSV files found in that directory at all)"
        more = f"\n  ... and {len(nearby_csvs) - 15} more" if len(nearby_csvs) > 15 else ""
        raise FileNotFoundError(
            f"\nExpected file not found:\n  {path}\n\n"
            f"This almost always means output_prefix / output_dir / param_list "
            f"(sigma_J, tau_w) / n_realizations / noise_std here don't exactly "
            f"match what you used in network_sde_simulate.py when the CSVs were "
            f"written -- double check those values.\n\n"
            f"CSV files actually present in '{output_dir}':\n  {preview}{more}"
        )

    results = []

    for sigma_J, tau_w in param_list:
        combo_prefix = f"{output_prefix}_sgJ={sigma_J}_tauw={tau_w}"

        # --- timeseries -> V, W, t -------------------------------------
        ts_path = os.path.join(output_dir, f"{combo_prefix}_timeseries.csv")
        _check_exists(ts_path, output_dir)
        ts_df = pd.read_csv(ts_path).sort_values(["realization", "neuron", "t"])
        n_realizations = ts_df["realization"].nunique()
        n = ts_df["neuron"].nunique()
        t = np.sort(ts_df["t"].unique())
        n_times = len(t)
        V = ts_df["v"].to_numpy().reshape(n_realizations, n, n_times)
        W = ts_df["w"].to_numpy().reshape(n_realizations, n, n_times)

        # --- coupling -> Js (list of J matrices) ------------------------
        coupling_path = os.path.join(output_dir, f"{combo_prefix}_coupling.csv")
        _check_exists(coupling_path, output_dir)
        coupling_df = pd.read_csv(coupling_path)
        Js = []
        for s_idx in range(n_realizations):
            sub = coupling_df[coupling_df["realization"] == s_idx].sort_values(["i", "j"])
            Js.append(sub["J"].to_numpy().reshape(n, n))

        # --- autocorrelation ---------------------------------------------
        autocorr_path = os.path.join(output_dir, f"{combo_prefix}_autocorr.csv")
        _check_exists(autocorr_path, output_dir)
        autocorr_df = pd.read_csv(autocorr_path)
        lags = autocorr_df["lag"].to_numpy()
        C_raw = autocorr_df["autocorr_raw"].to_numpy()
        C_norm = autocorr_df["autocorr_norm"].to_numpy()

        # --- trajectory distance (s=0) ------------------------------------
        dist_path = os.path.join(output_dir, f"{output_prefix}_sgJ={sigma_J}_tauw={tau_w}_distance.csv")
        _check_exists(dist_path, output_dir)
        dist_df = pd.read_csv(dist_path)
        d_t = dist_df["t"].to_numpy()
        d_raw = dist_df["distance_raw"].to_numpy()
        d_norm = dist_df["distance_norm"].to_numpy()

        # --- lagged trajectory distances, one per s -----------------------
        if s_list is None:
            pattern = os.path.join(
                output_dir, f"{output_prefix}_s=*_sgJ={sigma_J}_tauw={tau_w}_distance.csv"
            )
            found_s_values = []
            for path in glob.glob(pattern):
                m = re.search(r"_s=([^_]+)_sgJ=", os.path.basename(path))
                if m:
                    found_s_values.append(float(m.group(1)))
            this_s_list = sorted(found_s_values)
        else:
            this_s_list = list(s_list)

        lagged_distance = {}
        for s in this_s_list:
            ld_path = os.path.join(
                output_dir, f"{output_prefix}_s={s}_sgJ={sigma_J}_tauw={tau_w}_distance.csv"
            )
            _check_exists(ld_path, output_dir)
            ld_df = pd.read_csv(ld_path)
            lagged_distance[s] = {
                "t": ld_df["t"].to_numpy(),
                "d_raw": ld_df["distance_raw"].to_numpy(),
                "d_norm": ld_df["distance_norm"].to_numpy(),
            }

        results.append({
            "sigma_J": sigma_J, "tau_w": tau_w, "t": t, "V": V, "W": W, "Js": Js,
            "lags": lags, "C_raw": C_raw, "C_norm": C_norm,
            "V2": None, "W2": None,
            "d_t": d_t, "d_raw": d_raw, "d_norm": d_norm,
            "lagged_distance": lagged_distance,
        })

    return results


# ---------------------------------------------------------------------------
# Multi-parameter comparison plots
# ---------------------------------------------------------------------------
 


def plot_parameter_sweep(results, t_max=None, t_max_d=None, t_max_s=None,
                          d_ylim_tt=(0, 1e3), d_ylim_s=None,
                          spline_order=None, d_spline_order=None,
                          d_norm_num_yticks=6,
                          neuron_indices=(0, 1, 2, 3), realization_index=None,
                          ncols=None, panel_figsize=(8, 4),
                          label_fontsize=16, title_fontsize=16, tick_fontsize=16,
                          legend_fontsize=16, panel_label_fontsize=16):
    r"""
    Produce the combined figure from an already-computed `results` list
    (from `run_parameter_sweep` or `load_parameter_sweep_from_csv`) -- this
    is the PURE PLOTTING half of what used to be `compare_parameter_sweep`
    (no simulation, no recomputation). Call this as many times as you like
    with different formatting arguments to experiment with the plot without
    re-running anything.

    Produces ONE combined figure with (len(results) + 2 + n_s) panels,
    where n_s = number of distinct shift values s found in
    results[i]['lagged_distance'] (assumed the same across all entries in
    `results`), arranged in a grid (default: one row):

      - one panel PER (sigma_J, tau_w) combination, showing that
        combination's individual-neuron traces (`neuron_indices`, from one
        realization) together with the population mean, all on that panel's
        own axes.
      - one panel with the normalized autocorrelation curves for every
        combination overlaid together.
      - one panel with the NORMALIZED trajectory-distance curve dbar(t,t),
        symlog y-axis, for every combination overlaid together.
      - one SEPARATE panel PER shift value s, each showing dbar(t,t+s) for
        every combination overlaid together (NOT merged across s).

    See compute_trajectory_distance / compute_lagged_trajectory_distance
    for the exact formulas.

    Parameters
    ----------
    results : list of dicts, as returned by run_parameter_sweep or
        load_parameter_sweep_from_csv
    t_max : optional cutoff for the response-plot x-axis
    t_max_d : optional cutoff for the dbar(t,t) panel's x-axis (independent
        of `t_max` and `t_max_s`)
    t_max_s : optional cutoff for the dbar(t,t+s) panels' x-axis
        (independent of `t_max` and `t_max_d`)
    d_ylim_tt : (ymin, ymax) tuple applied to the y-axis of the dbar(t,t)
        panel. Default (0, 1e3). Pass None to autoscale instead (matplotlib
        picks the range from the data). This panel uses a SYMLOG scale
        (linear near 0 so the axis CAN include exactly 0, logarithmic
        beyond a small threshold), so a finite ymin of 0 is valid here,
        unlike a true log scale.
    d_ylim_s : y-axis range(s) for the dbar(t,t+s) panels -- None (autoscale
        each independently), a single (ymin, ymax) (applied to all), or a
        list with one (ymin, ymax)-or-None entry per distinct s (in sorted
        order) -- see compute_lagged_trajectory_distance
    spline_order : optional, passed to the response/autocorrelation plots
    d_spline_order : optional, passed to the distance plots instead of
        `spline_order` -- see run_parameter_sweep's caller / earlier
        discussion for why this should usually stay None for spiky d(t) data
    d_norm_num_yticks : max number of y-axis tick labels shown on the
        dbar(t,t) panel (symlog scale). With a tiny auto-detected linthresh,
        symlog can otherwise place a tick at every decade (e.g. 1e-15,
        1e-14, ..., 1e+3), which overlaps and becomes unreadable. Default 6.
    neuron_indices : individual neurons to show in EVERY response panel
    realization_index : which realization's individual-neuron traces to
        plot in the response panels. If None (default), uses whatever each
        result dict's own 'realization_index' says (set by
        run_parameter_sweep, default 0).
    ncols : number of columns in the combined grid (default: one row)
    panel_figsize, label_fontsize, title_fontsize, tick_fontsize,
    legend_fontsize, panel_label_fontsize : as in compare_parameter_sweep

    Returns
    -------
    fig, axes : the combined figure and its 2D array of axes (unused
        panels, if any, are hidden)
    """
    import string

    n_params = len(results)
    # s values: assume every result has the same set of shifts (as produced
    # by a single run_parameter_sweep call); take them from the first entry,
    # in sorted order for a stable, predictable panel ordering
    s_list = sorted(results[0]["lagged_distance"].keys()) if n_params > 0 else []
    n_s = len(s_list)

    n_panels = n_params + 2 + n_s
    if ncols is None:
        ncols = n_panels
    nrows = int(np.ceil(n_panels / ncols))

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(panel_figsize[0] * ncols, panel_figsize[1] * nrows),
        squeeze=False,
    )
    axes_flat = axes.flatten()
    ax_autocorr = axes_flat[n_params]
    ax_dist_norm = axes_flat[n_params + 1]
    ax_dist_lagged_list = [axes_flat[n_params + 2 + k] for k in range(n_s)]

    for i, r in enumerate(results):
        sigma_J, tau_w = r["sigma_J"], r["tau_w"]
        t, V = r["t"], r["V"]
        lags, C_norm = r["lags"], r["C_norm"]
        d_raw, d_norm = r["d_raw"], r["d_norm"]
        this_realization_index = (
            realization_index if realization_index is not None
            else r.get("realization_index", 0)
        )

        # --- response panel i: this combination's neurons + mean ---------
        ax = axes_flat[i]
        t_arr = np.asarray(t)
        mask = np.ones_like(t_arr, dtype=bool)
        if t_max is not None:
            mask &= (t_arr <= t_max)

        V_real = V[this_realization_index] if V.ndim == 3 else V
        for neuron in neuron_indices:
            y = V_real[neuron][mask]
            x_plot, y_plot = _spline_curve(t_arr[mask], y, order=spline_order)
            ax.plot(x_plot, y_plot, label=f"neuron {neuron}")

        mu_t = population_mean_trace(V_real)
        x_mean, y_mean = _spline_curve(t_arr[mask], mu_t[mask], order=spline_order)
        ax.plot(x_mean, y_mean, color="k", linewidth=2, label=r"$\langle v_i(t) \rangle$")

        ax.set_xlabel("t", fontsize=label_fontsize)
        ax.set_ylabel(r"$v_i(t)$", fontsize=label_fontsize)
        ax.set_title(fr"$\sigma_J$={sigma_J:.3g}, $\tau_w$={tau_w:.3g}", fontsize=title_fontsize)
        if tick_fontsize is not None:
            ax.tick_params(axis="both", labelsize=tick_fontsize)
        ax.legend(fontsize=legend_fontsize)

        label = fr"$\sigma_J$={sigma_J:.3g}, $\tau_w$={tau_w:.3g}"

        # --- autocorrelation panel: overlay, legended by parameter -----
        plot_autocorrelation(lags, C_norm, ax=ax_autocorr, spline_order=spline_order, label=label,
                              label_fontsize=label_fontsize, title_fontsize=title_fontsize,
                              tick_fontsize=tick_fontsize, legend_fontsize=legend_fontsize)

        # --- dbar(t,t) panel: overlay, legended by parameter -----
        plot_trajectory_distance(t, d_norm, ax=ax_dist_norm, spline_order=d_spline_order,
                                  label=label, t_max=t_max_d, normalized=True,
                                  label_fontsize=label_fontsize, title_fontsize=title_fontsize,
                                  tick_fontsize=tick_fontsize, legend_fontsize=legend_fontsize)

        # --- one dbar(t,t+s) panel PER s: overlay by parameter, NOT merged across s ---
        for k, s in enumerate(s_list):
            ld = r["lagged_distance"][s]
            plot_trajectory_distance(ld["t"], ld["d_norm"], ax=ax_dist_lagged_list[k],
                                      spline_order=d_spline_order,
                                      label=label, t_max=t_max_s, normalized=True,
                                      label_fontsize=label_fontsize, title_fontsize=title_fontsize,
                                      tick_fontsize=tick_fontsize, legend_fontsize=legend_fontsize)

    # dbar(t,t) and dbar(t,t+s) are normalized BY their own initial distance
    # (dbar(0,0) == 1 and dbar(0,s) == 1 by construction, for every curve),
    # so a single shared reference line at y=1 marks "the initial distance"
    # on these panels.
    ax_dist_norm.axhline(1, color="k", linestyle=":", linewidth=1, alpha=0.5)
    for ax_s in ax_dist_lagged_list:
        ax_s.axhline(1, color="k", linestyle=":", linewidth=1, alpha=0.5)

    ax_autocorr.set_title("Normalized autocorrelation", fontsize=title_fontsize)
    ax_dist_norm.set_ylabel(r"$\bar{d}(t,t)$", fontsize=label_fontsize)
    ax_dist_norm.set_title(r"$s$=0", fontsize=title_fontsize)
    # dbar(t,t) can span many orders of magnitude, but a true log scale can
    # never include 0 (log(0) is undefined), so we use symlog (linear near
    # 0, logarithmic beyond a small threshold) instead, which lets
    # d_ylim_tt's bottom be exactly 0.
    d_norm_values = np.concatenate([r["d_norm"] for r in results])
    positive_d_norm = d_norm_values[d_norm_values > 0]
    norm_linthresh = positive_d_norm.min() if positive_d_norm.size > 0 else 1e-10
    ax_dist_norm.set_yscale("symlog", linthresh=norm_linthresh)
    if d_ylim_tt is not None:
        ax_dist_norm.set_ylim(*d_ylim_tt)
    norm_yaxis_locator = mticker.SymmetricalLogLocator(base=10, linthresh=norm_linthresh)
    norm_yaxis_locator.set_params(numticks=d_norm_num_yticks)
    ax_dist_norm.yaxis.set_major_locator(norm_yaxis_locator)
    # resolve d_ylim_s into one (ymin, ymax)-or-None entry per s in s_list:
    #   None            -> every panel autoscales
    #   a single (a, b)  -> every panel gets this same range
    #   a list of ranges -> each panel gets its own range, matching s_list order
    if d_ylim_s is None:
        resolved_d_ylim_s = [None] * n_s
    elif (len(d_ylim_s) == 2 and
          all(isinstance(v, (int, float)) or v is None for v in d_ylim_s)):
        resolved_d_ylim_s = [d_ylim_s] * n_s
    else:
        if len(d_ylim_s) != n_s:
            raise ValueError(
                f"d_ylim_s must be None, a single (ymin, ymax) pair, or a list with "
                f"one entry per distinct s found in results (n_s={n_s}), got {d_ylim_s!r}"
            )
        resolved_d_ylim_s = list(d_ylim_s)

    for k, s in enumerate(s_list):
        ax_s = ax_dist_lagged_list[k]
        ax_s.set_ylabel(r"$\bar{d}(t,t+s)$", fontsize=label_fontsize)
        ax_s.set_title(fr"$s$={s:.3g}", fontsize=title_fontsize)
        if resolved_d_ylim_s[k] is not None:
            ax_s.set_ylim(*resolved_d_ylim_s[k])

    # hide any unused panels (e.g. if n_panels doesn't fill the grid)
    for j in range(n_panels, len(axes_flat)):
        axes_flat[j].axis("off")

    # panel labels (a), (b), (c), ... in reading order: response panels,
    # then the normalized autocorrelation overlay, then dbar(t,t), then one
    # dbar(t,t+s) panel per s (in sorted order) last
    for idx in range(n_panels):
        letter = string.ascii_lowercase[idx] if idx < 26 else f"a{idx}"
        axes_flat[idx].text(-0.12, 1.12, f"({letter})", transform=axes_flat[idx].transAxes,
                             fontsize=panel_label_fontsize, fontweight="bold",
                             va="top", ha="right")

    fig.tight_layout()
    return fig, axes




# ---------------------------------------------------------------------------
# Example: load the CSVs saved by network_sde_simulate.py and plot them
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    print(f"Reading CSVs from / writing figures to: {os.getcwd()}")

    # --- these MUST match what network_sde_simulate.py used ---------------
    tau_w = 0.5
    param_list = [(1.7, tau_w), (2.1, tau_w), (2.5, tau_w)]
    s_list = (3.0,)
    noise_std = 0.001
    n_realizations = 1
    alpha = 0.0
    beta = 0.0
    gamma = 0.0
    output_prefix = fr"run_noise={noise_std}_reals={n_realizations}_nlvAlpha={alpha}_nlwBeta={beta}_nlvGamma={gamma}"
    output_dir = r"C:\Users\AlirezaGharahi\OneDrive - University of Lethbridge\Desktop\New folder (5)\Current\Simulations"

    # --- plot-formatting parameters: freely experiment with these without
    #     needing to re-run network_sde_simulate.py -----------------------
    t_max = 50
    t_max_d = 20      # x-axis cutoff for the dbar(t,t) panel
    t_max_s = 20      # x-axis cutoff for the dbar(t,t+s) panels (independent
                       # of t_max_d -- choose it separately)
    d_ylim_tt = (0, 1e7)  # y-axis range for the dbar(t,t) panel (symlog
                          # scale, so 0 is a valid bottom); pass None to
                          # autoscale instead
    d_ylim_s = [(0, 5)]  # y-axis range PER s in s_list, in the same order
                          # (one entry per panel); or a single (ymin, ymax)
                          # for all of them, or None to autoscale each
    label_fontsize = 16
    title_fontsize = 16
    tick_fontsize = 16
    legend_fontsize = 16
    panel_label_fontsize = 14
    spline_order = 2      # smoothing for the response/autocorrelation panels
    d_spline_order = None # smoothing for the dbar(t,t)/dbar(t,t+s) panels --
                           # kept independent (and off by default) since d(t)
                           # can have sharp spikes that a spline would
                           # overshoot into artifactual negative dips

    print("Loading simulated data from CSV (no simulation is run here)...")
    results = load_parameter_sweep_from_csv(
        param_list=param_list, output_prefix=output_prefix, output_dir=output_dir,
        s_list=s_list,
    )

    fig, axes = plot_parameter_sweep(
        results, t_max=t_max, t_max_d=t_max_d, t_max_s=t_max_s,
        d_ylim_tt=d_ylim_tt, d_ylim_s=d_ylim_s,
        spline_order=spline_order, d_spline_order=d_spline_order,
        neuron_indices=(1, 2, 3), ncols=1,
        label_fontsize=label_fontsize, title_fontsize=title_fontsize,
        tick_fontsize=tick_fontsize, legend_fontsize=legend_fontsize,
        panel_label_fontsize=panel_label_fontsize,
    )
    fig.savefig(fr"C:\Users\AlirezaGharahi\OneDrive - University of Lethbridge\Desktop\New folder (5)\Current\Simulations\combined_noise={noise_std} sigmaJ_sweep - tauw={tau_w} - reals={n_realizations}_nlvAlpha={alpha}_nlwBeta={beta}_nlvGamma={gamma}.png", dpi=150)
    print("Saved combined figure.")
