import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import TwoSlopeNorm, ListedColormap

# Same output directory solve2d.py writes/reads its checkpoint from.
OUTPUT_DIR = r"C:\Users\AlirezaGharahi\OneDrive - University of Lethbridge\Desktop\New folder (5)\Current\Lyapunov whole profile"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Enter the noise level when prompted (just press Enter for the default,
# noiseless case sigma_v=0) -- must match whatever sigma_v you used when you
# ran solve2d.py, since that's what's baked into the checkpoint filename.
# Command-line arguments still work too (`python make_plot.py 0.3`); the
# prompt only appears if no argument was given.
if len(sys.argv) > 1:
    SIGMA_V = float(sys.argv[1])
else:
    raw = input("Enter sigma_v (noise level) to plot, or press Enter for 0.0: ").strip()
    SIGMA_V = float(raw) if raw else 0.0
ckpt_name = f"lyap_grid_sigmav_{SIGMA_V:.3f}.npz"

d = np.load(os.path.join(OUTPUT_DIR, ckpt_name))
sigmaJ_grid = d["sigmaJ_grid"]
tauw_grid = d["tauw_grid"]
lam_grid = d["lam_grid"]

b = 0.8  # must match the b used in solve2d.py

fig, ax = plt.subplots(figsize=(7.5, 6))

vmax = 0.1
vmin = -2.5
# TwoSlopeNorm forces the colormap's neutral point to sit exactly at
# lambda_m=0, so positive values are unambiguously distinguishable from
# negative values regardless of the asymmetric data range.
norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

# Plain 'rainbow' alone doesn't give a clean order/chaos split: its
# midpoint is green/cyan, not a sharp boundary, so small positive and
# small negative values near the critical line would both look greenish
# and be hard to tell apart. Instead we build a custom colormap that
# keeps rainbow's multi-hue gradation WITHIN each sign but forces a clean
# break exactly at lambda_m=0: the negative half is drawn from rainbow's
# blue-to-green range (deep order = blue, near-critical order = green),
# the positive half from its yellow-to-red range (near-critical chaos =
# yellow, deep chaos = red) -- skipping the ambiguous green/yellow band
# in between, so there's a visible jump in hue right at the critical line
# itself, reinforcing the black zero-contour.
_neg = plt.cm.rainbow(np.linspace(0.0, 0.40, 128))   # blue -> green (order)
_pos = plt.cm.rainbow(np.linspace(0.60, 1.0, 128))    # yellow -> red (chaos)
cmap = ListedColormap(np.vstack([_neg, _pos]), name="rainbow_diverging")

im = ax.pcolormesh(sigmaJ_grid, tauw_grid, lam_grid, shading="gouraud",
                    cmap=cmap, norm=norm)

# critical line: lambda_m = 0 contour
cs = ax.contour(sigmaJ_grid, tauw_grid, lam_grid, levels=[0.0],
                 colors="black", linewidths=1.8)
ax.clabel(cs, fmt="critical line", fontsize=8)

# linear-stability boundary of the fixed point, sigma_J = min(1+1/b, 1+b/tau_w)
# (the analytic bound from prior work, e.g. Beiran & Ostojic 2019, as
# discussed in the manuscript's Discussion section) -- plotted for
# comparison against the full replica lambda_m=0 line above. This bound was
# derived for the NOISELESS fixed point, so it isn't a meaningful reference
# once sigma_v>0 -- only show it in the noiseless case.
if SIGMA_V == 0.0:
    with np.errstate(divide="ignore"):
        sigmaJ_linear = np.minimum(1 + 1/b, 1 + b/tauw_grid)
    # White with a thin black outline so it stays visible against every hue in
    # the rainbow background (a single flat color would blend in somewhere
    # across blue/green/yellow/red).
    ax.plot(sigmaJ_linear, tauw_grid, linestyle="--", color="white", linewidth=2.2,
            path_effects=[pe.Stroke(linewidth=3.6, foreground="black"), pe.Normal()],
            label=r"linear stability: $\sigma_J=\min(1+1/b,\ 1+b/\tau_w)$")
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)

cbar = fig.colorbar(im, ax=ax)
# Explicit ticks so the colorbar's actual top (vmax=0.1) is clearly labeled
# -- otherwise matplotlib's automatic tick locator can stop at 0.0 and leave
# the small 0.0-to-0.1 sliver at the top unlabeled, making the bar look like
# it extends further than it does.
cbar.set_ticks([vmin, -2.0, -1.5, -1.0, -0.5, 0.0, vmax])
cbar.set_label(r"$\lambda_m$ (max Lyapunov exponent)", fontsize=14)
cbar.ax.tick_params(labelsize=12)

ax.set_xlabel(r"$\sigma_J$", fontsize=16)
ax.set_ylabel(r"$\tau_w$", fontsize=16)
ax.tick_params(axis="both", which="major", labelsize=13)
ax.set_title(f"Full $\\tau$-profile solve, $\\sigma_v={SIGMA_V:.3f}$\n"
              "red = chaotic ($\\lambda_m>0$), blue/green = ordered ($\\lambda_m<0$)",
              fontsize=13)

plt.tight_layout()
outpath = os.path.join(OUTPUT_DIR, f"lyapunov_phase_diagram_sigmav_{SIGMA_V:.3f}.png")
plt.savefig(outpath, dpi=180)
print(f"saved plot to {outpath}")