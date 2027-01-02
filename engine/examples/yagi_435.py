"""5-element Yagi for 435 MHz, 10 m up over average ground: tuned here, then checked and plotted."""
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from antenna import ALUMINUM, C, Model
import plots

LAM = C / 435
START = [-0.20, 0.17, 0.37, 0.60, 0.490, 0.465, 0.445, 0.440, 0.430]


def yagi(x, ground="average"):
    """x: reflector and director positions, then the five lengths, all in wavelengths."""
    pos = [x[0], 0, *x[1:4]]
    m = Model("5-element Yagi, 435 MHz, 10 m high", 435, ground, max_freq=445)
    for name, p, length in zip(("reflector", "driven", "director1", "director2", "director3"), pos, x[4:]):
        h = length * LAM / 2
        m.wire(name, (p * LAM, -h, 10), (p * LAM, h, 10), radius=0.002, segs=15, sigma=ALUMINUM)
    return m.source("driven")


def cost(x):
    if min(np.diff([x[0], 0, *x[1:4]])) < 0.08 or x[3] > 0.75:
        return 100
    r = yagi(x, "free space").solve(step=(3, 30))
    return -r.peak[0] + 0.15 * max(0, 20 - r.front_to_back) + 4 * max(0, r.swr() - 1.2)


if __name__ == "__main__":
    best = minimize(cost, START, method="Nelder-Mead", options={"maxfev": 350, "initial_simplex":
                    np.vstack([START] + [np.array(START) + 0.012 * np.eye(9)[i] for i in range(9)])}).x
    print("positions (mm):", np.round(np.array([best[0], 0, *best[1:4]]) * LAM * 1000, 1))
    print("lengths (mm):  ", np.round(best[4:] * LAM * 1000, 1))
    free, real = yagi(best, "free space"), yagi(best)
    print(free.solve(step=(1, 5)).report())
    r = real.solve(step=(0.5, 5))
    print(r.report())
    print(free.verify())
    out = os.path.join(os.path.dirname(HERE), "out")
    os.makedirs(out, exist_ok=True)
    plots.patterns(r, os.path.join(out, "yagi_435.png"))
    plots.swr(real.sweep(425, 445, 21), os.path.join(out, "yagi_435_swr.png"), title="5-element Yagi, 435 MHz")
    with open(os.path.join(out, "yagi_435.nec"), "w") as fh:
        fh.write(r.deck)
