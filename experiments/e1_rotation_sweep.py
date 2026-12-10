import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13})  # bigger text for the poster
from rotgame import Game, run

ETA = 0.1
A_STAR = 0.95436

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.5))

for alpha, label, color, steps in [(0.85, "settles", "tab:blue", 400),
                                   (A_STAR, "cycles", "tab:orange", 400),
                                   (1.0, "spirals out", "tab:red", 120)]:
    path = run(Game(alpha), 1.0, 0.0, ETA, steps)
    ax1.plot(path[:, 0], path[:, 1], color=color, label=f"{label} (alpha={alpha:.3f})")



ax1.set_aspect("equal")
ax1.set_title("Simultaneous Gradient Play", fontweight="bold")
ax1.set_xlabel(r"Attacker $x$")
ax1.set_ylabel(r"Defender $y$")
ax1.plot(0, 0, "k*", markersize=12, label=r"equilibrium $(x^*, y^*) = (0, 0)$")
ax1.legend(prop={"weight": "bold"}, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

alphas = np.linspace(0, 1, 400)
factors = np.abs(1 - ETA*((1 - alphas) + 1j*alphas))
ax2.plot(alphas, factors, label="multiplier per step")
ax2.axhline(1, linestyle="--", color="gray", label="1 = cycles forever")
ax2.axvline(A_STAR, color="tab:orange", label=rf"$\alpha^*$ = {A_STAR:.3f}")
ax2.set_title("How much Adversity\nStops Training From Settling?", fontweight="bold")
ax2.set_xlabel(r"Rotational share $\alpha$  ($\mu = 1-\alpha$)")
ax2.set_ylabel(r"Distance multiplier per step, $|c|$")
ax2.legend(prop={"weight": "bold"}, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
ax2.set_ylim(0.89, 1.015)                                  # a taller red band, so its label fits
ax2.axhspan(0.89, 1.0, color="tab:blue", alpha=0.08)
ax2.axhspan(1.0, 1.015, color="tab:red", alpha=0.12)


ax2.text(0.0, 1.0075, r"$|c| \geq 1$: never settles → cycles or spirals out",
         fontsize=11.5, fontweight="bold", color="tab:red", va="center")
ax2.text(0.0, 0.975, r"$|c| < 1$: distance shrinks every step" + "\n" + "→ training settles",
         fontsize=13, fontweight="bold", color="tab:blue")
fig.tight_layout()
fig.savefig("figures/e1_rotation_sweep.png", dpi=300)
plt.show()
