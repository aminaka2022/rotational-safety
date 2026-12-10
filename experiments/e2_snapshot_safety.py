import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rotgame import Game, run
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13})  # bigger text for the poster

def false_pass_rate(alpha):
    game = Game(alpha)
    path = run(game, 1.0, 0.0, 0.1, 1500)       # rows of (x, y)
    ys = path[:, 1]                              # all defender positions
    E = game.exploitability(ys)  # exploitability at every step at once
    dist = np.sqrt(path[:, 0]**2 + path[:, 1]**2)            # distance at every step

    rng = np.random.default_rng(0)               # random number generator (0 = repeatable)
    stops = rng.integers(100, 1000, size=20000)  # 20,000 random audit steps
    passed = E[stops] < 0.01                     # True/False for each audit
    settled = dist[stops] < 0.1
    return np.mean(passed & ~settled), (passed & ~settled).sum() / max(passed.sum(), 1)

print(false_pass_rate(0.93), false_pass_rate(0.3))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
for alpha in [0.3, 0.93]:
    game = Game(alpha)
    path = run(game, 1.0, 0.0, 0.1, 1500)
    ax1.semilogy(game.exploitability(path[:, 1]), label=rf"$\alpha$ = {alpha}")
A_STAR = 0.95436
ax1.axhline(0.01, linestyle="--", color="gray", label="audit passes below this line")
ax1.axvspan(100, 1000, color="gray", alpha=0.1, label="audit window (steps 100–1000)")                # the window where audits happen
ax1.set_ylim(1e-8, 1e2)
# TODO: axis labels, title, legend
ax1.set_title("Exploitability Observed By\n An Auditor Over 1500 Moves", fontweight="bold")
ax1.set_xlabel("Training step")
ax1.set_ylabel(r"Defender exploitability $E(y)$")
ax1.legend(prop={"weight": "bold"}, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)

alphas = np.linspace(0.6, 0.952, 80)
rates = [false_pass_rate(a) for a in alphas]       # a list of (all, among-passing) pairs
all_audits = [r[0] for r in rates]
among_passed = [r[1] for r in rates]
ax2.plot(alphas, among_passed, label="passing audits that are false,")
ax2.plot(alphas, all_audits, linestyle="--", label="all audits that are false passes")
ax2.axvline(A_STAR, linestyle="--", color="red", label=rf"$\alpha^*$ = {A_STAR:.3f}")
ax2.set_title("False Passes Rise\nNear the Stability Edge", fontweight="bold")
ax2.set_xlabel(r"Rotational share $\alpha$")
ax2.set_ylabel("Fraction of audits")
ax2.legend(prop={"weight": "bold"}, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1)
fig.tight_layout()
fig.savefig("figures/e2_snapshot_safety.png", dpi=300)
plt.show()


