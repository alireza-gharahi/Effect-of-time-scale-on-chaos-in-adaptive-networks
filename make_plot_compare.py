import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import TwoSlopeNorm, ListedColormap

# Same output directory all the solve/plot scripts use.
OUTPUT_DIR = r"C:\Users\AlirezaGharahi\OneDrive - University of Lethbridge\Desktop\New folder (5)\Current\Lyapunov whole profile"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Enter the noise level when prompted (just press Enter for the default,
# noiseless case sigma_v=0) -- must match whatever sigma_v both underlying
# files were computed at. Command-line arguments still work too
# (`python make_plot_compare.py 0.3 linear`); prompts only appear for
# whichever argument wasn't given.
if len(sys.argv) > 1:
    SIGMA_V = float(sys.argv[1])
else:
    raw = input("Enter sigma_v (noise level) to plot, or press Enter for 0.0: ").strip()
    SIGMA_V = float(raw) if raw else 0.0

if len(sys.argv) > 2:
    ANSATZ = sys.argv[2].strip().lower()
else:
    raw = input("Which ansatz critical line to overlay -- 'linear' or 'exponential' "
                "(or press Enter for linear): ").strip().lower()
    ANSATZ = raw if raw else "linear"
if ANSATZ.startswith("lin"):
    ANSATZ = "linear"
elif ANSATZ.startswith("exp"):
    ANSATZ = "exponential"
else:
    raise ValueError(f"unrecognized ansatz '{ANSATZ}' -- expected 'linear' or 'exponential'")


def critical_line_1d(sigmaJ_grid, tauw_grid, lam_grid):
    """Extract the critical line via simple ROW-BY-ROW 1D interpolation:
    for each tau_w, find the LEFTMOST negative-to-positive sign change in
    sigmaJ and linearly interpolate the exact crossing.

    Uses the leftmost (not rightmost) crossing: for this ansatz, in a
    narrow band around tau_w<~0.3-0.4, the c0 self-consistency (kernel
    integral) and the lambda_max=0 eigenvalue crossing genuinely don't
    coincide -- c0 becomes nonzero at one sigmaJ, but lambda_max (built
    from that same c0) dips back negative before crossing zero for good
    slightly later, giving up to 3 crossings in a small sigmaJ window
    (confirmed directly, e.g. at tau_w=0: crossings at sigmaJ=2.243,
    2.279, 2.386). The leftmost crossing matches where c0 itself first
    becomes self-consistently nonzero -- the true bifurcation point -- and
    is continuous with the single clean crossing seen at larger tau_w
    (tau_w >~ 0.4, where this inconsistency disappears and there's only
    one crossing regardless of which end you pick).
    """
    tw_out, sJ_out = [], []
    for i, tw in enumerate(tauw_grid):
        row = lam_grid[i]
        crossings = np.where((row[:-1] < 0) & (row[1:] >= 0))[0]
        if len(crossings) == 0:
            continue
        c = crossings[0]  # leftmost crossing
        sJ_cross = sigmaJ_grid[c] + (0 - row[c]) * (sigmaJ_grid[c + 1] - sigmaJ_grid[c]) / (row[c + 1] - row[c])
        tw_out.append(tw)
        sJ_out.append(sJ_cross)
    return np.array(sJ_out), np.array(tw_out)


# ---- full exact solve (solve2d.py) ----
full_name = f"lyap_grid_sigmav_{SIGMA_V:.3f}.npz"
d_full = np.load(os.path.join(OUTPUT_DIR, full_name))
sigmaJ_full = d_full["sigmaJ_grid"]
tauw_full = d_full["tauw_grid"]
lam_full = d_full["lam_grid"]

# ---- ansatz solve (solve_reduced_c0ansatz.py), critical line only ----
ansatz_name = f"reduced_c0ansatz_{ANSATZ}_sigmav_{SIGMA_V:.3f}.npz"
d_ansatz = np.load(os.path.join(OUTPUT_DIR, ansatz_name))
sigmaJ_ansatz = d_ansatz["sigmaJ_grid"]
tauw_ansatz = d_ansatz["tauw_grid"]
lam_ansatz = d_ansatz["lam_grid"]

b = 0.8

fig, ax = plt.subplots(figsize=(7.5, 6))

vmax = 0.1
vmin = -2.5
norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

_neg = plt.cm.rainbow(np.linspace(0.0, 0.40, 128))   # blue -> green (order)
_pos = plt.cm.rainbow(np.linspace(0.60, 1.0, 128))    # yellow -> red (chaos)
cmap = ListedColormap(np.vstack([_neg, _pos]), name="rainbow_diverging")

# Full exact result: the color field -- kept on the ORIGINAL grid, since
# pcolormesh's own shading="gouraud" already renders it smoothly.
im = ax.pcolormesh(sigmaJ_full, tauw_full, lam_full, shading="gouraud",
                    cmap=cmap, norm=norm)

# Full exact critical line: plain contour on the original grid (this one
# was already fine as-is -- no interpolation needed).
cs_full = ax.contour(sigmaJ_full, tauw_full, lam_full, levels=[0.0],
                      colors="black", linewidths=2.0)
ax.clabel(cs_full, fmt="exact critical line", fontsize=8)

# Ansatz critical line: extracted via row-by-row 1D interpolation, using
# the LEFTMOST crossing (see critical_line_1d docstring) -- matches where
# c0 itself first becomes self-consistently nonzero, the true bifurcation
# point.
sJ_a, tw_a = critical_line_1d(sigmaJ_ansatz, tauw_ansatz, lam_ansatz)
ax.plot(sJ_a, tw_a, linestyle="--", color="white", linewidth=2.4,
        path_effects=[pe.Stroke(linewidth=3.8, foreground="black"), pe.Normal()],
        label=f"{ANSATZ} ansatz critical line")
ax.legend(loc="upper right", fontsize=10, framealpha=0.9)

cbar = fig.colorbar(im, ax=ax)
cbar.set_ticks([vmin, -2.0, -1.5, -1.0, -0.5, 0.0, vmax])
cbar.set_label(r"$\lambda_{\max}$ (full exact solve)", fontsize=14)
cbar.ax.tick_params(labelsize=12)

ax.set_xlabel(r"$\sigma_J$", fontsize=16)
ax.set_ylabel(r"$\tau_w$", fontsize=16)
ax.tick_params(axis="both", which="major", labelsize=13)
ax.set_title(f"Full solve (color) vs {ANSATZ}-ansatz critical line (dashed), "
             f"$\\sigma_v={SIGMA_V:.3f}$",
              fontsize=13)

plt.tight_layout()
outpath = os.path.join(OUTPUT_DIR, f"compare_full_vs_{ANSATZ}_sigmav_{SIGMA_V:.3f}.png")
plt.savefig(outpath, dpi=180)
print(f"saved plot to {outpath}")

