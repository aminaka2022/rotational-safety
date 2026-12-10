import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import matplotlib.pyplot as plt
from rotgame import Game, run

ETA, STEPS, LAM = 0.1, 1200, 0.1
true_eq = np.array([1.0, 1.0])

runs = [
    ("plain gradient",      Game(1.0, mu=0.0, x_star=1.0, y_star=1.0),          "gd"),
    ("extragradient",       Game(1.0, mu=0.0, x_star=1.0, y_star=1.0),          "eg"),
    ("optimistic gradient", Game(1.0, mu=0.0, x_star=1.0, y_star=1.0),          "ogd"),
    ("regularized",         Game(1.0, mu=0.0, lam=LAM, x_star=1.0, y_star=1.0), "gd"),
]

fig, ax = plt.subplots(figsize=(7, 4.5))
for label, game, method in runs:
    path = run(game, 2.0, 1.0, ETA, STEPS, method)
    dist = np.linalg.norm(path - true_eq, axis=1)
    ax.semilogy(dist, label=label)

bias = a, lam = 1.0, LAM
x_reg = a * (a - lam) / (a**2 + lam**2)
y_reg = 1 + lam * x_reg / a
bias = np.linalg.norm(np.array([x_reg, y_reg]) - true_eq)
ax.axhline(bias, linestyle=":", color="tab:red", label="regularization bias")
ax.set_xlabel("Training step")
ax.set_ylabel("Distance to true equilibrium")
ax.set_title("Pure rotation: which update rules settle?", fontweight="bold")
ax.set_ylim(1e-3, 1e3)
ax.legend(prop={"weight": "bold"})
fig.tight_layout()
fig.savefig("figures/e3_safeguards.png", dpi=300)
plt.show()