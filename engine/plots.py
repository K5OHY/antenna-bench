"""Pattern and SWR pictures for Results from antenna.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#257de0", "#f2a600", "#00b894"]
STYLES = ["-", "--", "-."]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
RINGS = [0, -3, -10, -20, -30]


def _r(db):
    return 0.89 ** (-np.asarray(db) / 2)          # the ARRL log-periodic polar scale


def patterns(results, path, elevation=None, azimuth=None, labels=None):
    """Elevation and azimuth cuts of one to three Results on a shared scale, saved to path.
    The cuts go through the first result's main lobe unless elevation / azimuth are given."""
    results = results if isinstance(results, (list, tuple)) else [results]
    if len(results) > len(COLORS):
        raise ValueError("compare at most three at a time")
    labels = labels or [r.title for r in results]
    _, el0, az0 = results[0].peak
    el, az = el0 if elevation is None else elevation, az0 if azimuth is None else azimuth
    top = max(r.peak[0] for r in results)
    full = results[0].pattern[:, 0].max() > 90
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), subplot_kw={"projection": "polar"}, facecolor="white")
    for r, color, style, label in zip(results, COLORS, STYLES, labels):
        g = r.gain
        a = np.sort(90 - np.unique(r.pattern[:, 0]))
        ang = np.radians(np.concatenate([a, 180 - a[::-1]]))
        val = [g(e, az) for e in a] + [g(e, az + 180) for e in a[::-1]]
        axes[0].plot(ang, _r(np.array(val) - top), color=color, ls=style, lw=1.5, label=label)
        phis = np.unique(r.pattern[:, 1])
        val = np.array([g(el, p) for p in phis])
        axes[1].plot(np.radians(np.append(phis, 360)), _r(np.append(val, val[0]) - top), color=color, ls=style, lw=1.5)
    if not full:
        axes[0].set_thetamax(180)
    for ax, title in zip(axes, (f"Elevation, azimuth {az:.0f}°", f"Azimuth, elevation {el:.0f}°")):
        ax.set_title(title, color=INK, fontsize=12, pad=14)
        ax.set_ylim(0, 1)
        ax.set_yticks(_r(RINGS), [f"{top + d:.0f}" for d in RINGS], fontsize=8, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(color=GRID)
        ax.spines["polar"].set_color(GRID)
    axes[0].set_rlabel_position(78)
    if len(results) > 1:
        fig.legend(loc="lower center", ncols=len(results), frameon=False, labelcolor=INK)
        heading = "Radiation patterns, dBi"
    else:
        heading = f"{labels[0]}, dBi"
    fig.suptitle(heading, color=INK, fontsize=13, y=1.02)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def swr(results, path, z0=50, title="SWR"):
    """SWR against frequency from Model.sweep()."""
    fig, ax = plt.subplots(figsize=(8, 4), facecolor="white")
    ax.plot([r.freq for r in results], [min(r.swr(z0), 10) for r in results], color=COLORS[0], lw=2)
    ax.axhline(2, color=MUTED, lw=1, ls=":")
    ax.set(xlabel="MHz", ylabel=f"SWR ({z0:g} Ω)", ylim=(1, 5))
    ax.set_title(title, color=INK, loc="left")
    ax.grid(color=GRID)
    ax.tick_params(colors=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
