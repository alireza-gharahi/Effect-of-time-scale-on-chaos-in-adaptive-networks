import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# Same output directory solve_reduced_full.py writes/reads its checkpoint from.
OUTPUT_DIR = r"C:\Users\AlirezaGharahi\OneDrive - University of Lethbridge\Desktop\New folder (5)\Current\Lyapunov whole profile"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Enter the noise level when prompted (just press Enter for the default,
# noiseless case sigma_v=0) -- must match whatever sigma_v you used when you
# ran solve_reduced_full.py, since that's what's baked into the checkpoint
# filename. Command-line arguments still work too
# (`python make_plot_c0_ansatz.py 0.3 linear`); prompts only appear for
# whichever argument wasn't given.
if len(sys.argv) > 1:
    SIGMA_V = float(sys.argv[1])
else:
    raw = input("Enter sigma_v (noise level) to plot, or press Enter for 0.0: ").strip()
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
    raise ValueError(f"unrecognized ansatz '{ANSATZ}' -- expected 'linear' or 'exponential'")

ckpt_name = f"reduced_c0ansatz_{ANSATZ}_sigmav_{SIGMA_V:.3f}.npz"

d = np.load(os.path.join(OUTPUT_DIR, ckpt_name))
sigmaJ_grid = d["sigmaJ_grid"]
tauw_grid = d["tauw_grid"]
lam_grid = d["lam_grid"]
c0_grid = d["c0_grid"]

b = 0.8  # must match the b used in solve_reduced_full.py

fig, ax = plt.subplots(figsize=(7.5, 6))

# Same "hard zero vs nonzero" treatment as make_plot_c0.py: c0=0 (trivial,
# ordered) rendered as a single flat color, anything nonzero (chaotic
# branch) colored by magnitude -- see that file's comments for why a plain
# smooth colormap starting at 0 doesn't show this distinction well.
ZERO_THRESH = 1e-4
vmax = float(np.nanmax(c0_grid))
cmap = plt.cm.viridis.copy()
cmap.set_under("lightgray")
norm = Normalize(vmin=ZERO_THRESH, vmax=vmax, clip=False)

im = ax.pcolormesh(sigmaJ_grid, tauw_grid, c0_grid, shading="nearest",
                    cmap=cmap, norm=norm)

# critical line: lambda_max = 0 contour, from this SAME ansatz solve's
# own lam_grid (not the full exact solve's).
cs = ax.contour(sigmaJ_grid, tauw_grid, lam_grid, levels=[0.0],
                 colors="black", linewidths=1.8)
ax.clabel(cs, fmt="critical line", fontsize=8)

cbar = fig.colorbar(im, ax=ax, extend="min")
_ticks = np.linspace(ZERO_THRESH, vmax, 6)
cbar.set_ticks(_ticks)
cbar.set_ticklabels(["0"] + [f"{t:.2g}" for t in _ticks[1:]])
cbar.set_label(r"$c_0 = G_{vv}(0)$ (equal-time variance)", fontsize=14)
cbar.ax.tick_params(labelsize=12)

ax.set_xlabel(r"$\sigma_J$", fontsize=16)
ax.set_ylabel(r"$\tau_w$", fontsize=16)
ax.tick_params(axis="both", which="major", labelsize=13)
ansatz_desc = (r"$G_{vv}(\tau)=c_0+c_1\tau$ (clipped)" if ANSATZ == "linear"
               else r"$G_{vv}(\tau)=c_0 e^{-k\tau}$")
ax.set_title(f"Ansatz solve ({ANSATZ}), $c_0$ self-consistent (spectral), $\\sigma_v={SIGMA_V:.3f}$\n"
              "flat (lightgray) = exactly ordered ($c_0=0$), colored = chaotic ($c_0>0$)",
              fontsize=13)

plt.tight_layout()
outpath = os.path.join(OUTPUT_DIR, f"c0_ansatz_{ANSATZ}_phase_diagram_sigmav_{SIGMA_V:.3f}.png")
plt.savefig(outpath, dpi=180)
print(f"saved plot to {outpath}")
