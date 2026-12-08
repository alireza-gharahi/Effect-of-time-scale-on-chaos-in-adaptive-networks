import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize

# Same output directory solve2d.py writes/reads its checkpoint from.
OUTPUT_DIR = r"C:\Users\AlirezaGharahi\OneDrive - University of Lethbridge\Desktop\New folder (5)\Current\Lyapunov whole profile"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Enter the noise level when prompted (just press Enter for the default,
# noiseless case sigma_v=0) -- must match whatever sigma_v you used when you
# ran solve2d.py, since that's what's baked into the checkpoint filename.
# Command-line arguments still work too (`python make_plot_c0.py 0.3`); the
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
c0_grid = d["c0_grid"]

b = 0.8  # must match the b used in solve2d.py

fig, ax = plt.subplots(figsize=(7.5, 6))

# c0 = G_vv(0) is non-negative by construction (it's an equal-time
# variance), and the physically important distinction is not so much its
# exact magnitude as whether it is EXACTLY ZERO (the trivial/ordered fixed
# point) or NONZERO (chaotic branch, however small). A smooth colormap
# starting at 0 can't show that: a tiny nonzero value sits right next to
# true zero at the bottom of the gradient and looks the same. Instead: any
# value below a small threshold (effectively zero, i.e. the trivial
# branch) is rendered as a single FLAT, unmistakable color; anything above
# it is colored by a sequential colormap according to its magnitude, so
# there's a hard visual boundary between "exactly ordered" and "chaotic"
# regardless of how small the nonzero values near the critical line are.
ZERO_THRESH = 1e-4  # values below this render as flat "zero" color
vmax = float(np.nanmax(c0_grid))
cmap = plt.cm.viridis.copy()
cmap.set_under("lightgray")  # flat color for c0 <= ZERO_THRESH
norm = Normalize(vmin=ZERO_THRESH, vmax=vmax, clip=False)

im = ax.pcolormesh(sigmaJ_grid, tauw_grid, c0_grid, shading="nearest",
                    cmap=cmap, norm=norm)

# critical line: lambda_m = 0 contour (still the physically meaningful
# order/chaos boundary here, even though the color field itself is c0).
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
    # White with a thin black outline so it stays visible against both the
    # flat "zero" background and the viridis-colored chaotic region.
    ax.plot(sigmaJ_linear, tauw_grid, linestyle="--", color="white", linewidth=2.2,
            path_effects=[pe.Stroke(linewidth=3.6, foreground="black"), pe.Normal()],
            label=r"linear stability: $\sigma_J=\min(1+1/b,\ 1+b/\tau_w)$")
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)

cbar = fig.colorbar(im, ax=ax, extend="min")
# Explicit ticks: the bottom of the visible (non-"under") range sits at
# ZERO_THRESH, which is close enough to 0 that we just label it "0" rather
# than a distracting "0.0001".
_ticks = np.linspace(ZERO_THRESH, vmax, 6)
cbar.set_ticks(_ticks)
cbar.set_ticklabels(["0"] + [f"{t:.2g}" for t in _ticks[1:]])
cbar.set_label(r"$c_0 = G_{vv}(0)$ (equal-time variance)", fontsize=14)
cbar.ax.tick_params(labelsize=12)

ax.set_xlabel(r"$\sigma_J$", fontsize=16)
ax.set_ylabel(r"$\tau_w$", fontsize=16)
ax.tick_params(axis="both", which="major", labelsize=13)
ax.set_title(f"Full $\\tau$-profile solve, $\\sigma_v={SIGMA_V:.3f}$\n"
              "flat (lightgray) = exactly ordered ($c_0=0$), colored = chaotic ($c_0>0$)",
              fontsize=13)

plt.tight_layout()
outpath = os.path.join(OUTPUT_DIR, f"c0_phase_diagram_sigmav_{SIGMA_V:.3f}.png")
plt.savefig(outpath, dpi=180)
print(f"saved plot to {outpath}")