import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rotgame import Game, run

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
    return np.mean(passed & ~settled)

print(false_pass_rate(0.93), false_pass_rate(0.3))

