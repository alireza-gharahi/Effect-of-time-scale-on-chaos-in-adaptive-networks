import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import TwoSlopeNorm, ListedColormap

OUTPUT_DIR = r"C:\Users\AlirezaGharahi\OneDrive - University of Lethbridge\Desktop\New folder (5)\Current\Lyapunov whole profile"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
    raise ValueError(f"unrecognized ansatz '{ANSATZ}'")

ckpt_name = f"reduced_full_{ANSATZ}_sigmav_{SIGMA_V:.3f}.npz"
d = np.load(os.path.join(OUTPUT_DIR, ckpt_name))
sigmaJ_grid = d["sigmaJ_grid"]
tauw_grid = d["tauw_grid"]
lam_grid = d["lam_grid"]

b = 0.8

fig, ax = plt.subplots(figsize=(7.5, 6))

vmax = max(0.1, float(np.nanmax(lam_grid)))
vmin = -2.5
norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

_neg = plt.cm.rainbow(np.linspace(0.0, 0.40, 128))
_pos = plt.cm.rainbow(np.linspace(0.60, 1.0, 128))
cmap = ListedColormap(np.vstack([_neg, _pos]), name="rainbow_diverging")

im = ax.pcolormesh(sigmaJ_grid, tauw_grid, lam_grid, shading="gouraud",
                    cmap=cmap, norm=norm)

cs = ax.contour(sigmaJ_grid, tauw_grid, lam_grid, levels=[0.0],
                 colors="black", linewidths=1.8)
ax.clabel(cs, fmt="critical line", fontsize=8)

if SIGMA_V == 0.0:
    with np.errstate(divide="ignore"):
        sigmaJ_linear = np.minimum(1 + 1/b, 1 + b/tauw_grid)
    ax.plot(sigmaJ_linear, tauw_grid, linestyle="--", color="white", linewidth=2.2,
            path_effects=[pe.Stroke(linewidth=3.6, foreground="black"), pe.Normal()],
            label=r"linear stability: $\sigma_J=\min(1+1/b,\ 1+b/\tau_w)$")
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)

cbar = fig.colorbar(im, ax=ax)
cbar.set_label(r"$\lambda_{\max}$", fontsize=14)
cbar.ax.tick_params(labelsize=12)

ax.set_xlabel(r"$\sigma_J$", fontsize=16)
ax.set_ylabel(r"$\tau_w$", fontsize=16)
ax.tick_params(axis="both", which="major", labelsize=13)
ansatz_desc = (r"$G_{vv}(\tau)=c_0+c_1\tau$ (clipped)" if ANSATZ == "linear"
               else r"$G_{vv}(\tau)=c_0 e^{-k\tau}$")
ax.set_title(f"Full eigenvalue problem, ansatz-derived $g(\\tau)$, $\\sigma_v={SIGMA_V:.3f}$\n"
              f"{ansatz_desc}  ($c_0$ self-consistent, $f_{{\\psi'}}$ via Mehler series)",
              fontsize=12)

plt.tight_layout()
outpath = os.path.join(OUTPUT_DIR, f"reduced_full_{ANSATZ}_sigmav_{SIGMA_V:.3f}.png")
plt.savefig(outpath, dpi=180)
print(f"saved plot to {outpath}")
