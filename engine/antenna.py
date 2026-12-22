"""Describe a wire antenna in a few lines of Python, solve it, and get checked numbers back.

    from antenna import Model
    m = Model("20 m dipole at 33 ft", freq=14.15, ground="average")
    m.wire("dipole", (0, -5.03, 10), (0, 5.03, 10), awg=14)
    m.source("dipole")                       # centre, by default
    r = m.solve(); print(r.report())
    print(m.verify())                        # power balance, convergence, second solver

Units: metres, MHz, ohms, dBi. z is up and z = 0 is the ground surface. Azimuth is counterclockwise
from +x, so +y is 90 degrees.

Solvers, all driven with standard NEC card decks:
  momwire  (default) B-spline method of moments, Sommerfeld ground, buried wires, stepped diameters
  nec2c    classic NEC-2, used as the second opinion for anything above ground
"""
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

C = 299.792458                     # m * MHz
COPPER, ALUMINUM, STEEL = 5.8e7, 2.5e7, 1.4e6      # S/m; aluminum is 6061-T6, steel is stainless
FT, INCH = 0.3048, 0.0254
#          relative permittivity, conductivity S/m
GROUNDS = {"very poor": (5, 0.001), "poor": (13, 0.002), "average": (13, 0.005), "good": (20, 0.0303),
           "fresh water": (80, 0.001), "salt water": (81, 5.0)}
TIMEOUT = 600


def awg_radius(n):
    return 0.127e-3 * 92 ** ((36 - n) / 39) / 2


class SolverError(RuntimeError):
    pass


def _exe(name):
    beside = os.path.join(os.path.dirname(sys.executable), name)
    path = beside if os.path.exists(beside) else shutil.which(name)
    if not path:
        raise SolverError(f"{name} is not installed; run engine/setup.sh")
    return path


@dataclass
class Wire:
    name: str
    a: tuple
    b: tuple
    radius: float
    segs: int
    sigma: float

    @property
    def length(self):
        return math.dist(self.a, self.b)


@dataclass
class Result:
    """One frequency. z has one impedance per source; pattern rows are theta, phi, gain dBi."""
    freq: float
    z: list
    pattern: np.ndarray
    p_in: float
    p_loss: float
    title: str = ""
    ground: str = ""
    solver: str = ""
    deck: str = field(default="", repr=False)
    volts: list = field(default_factory=list)

    def swr(self, z0=50, port=0):
        g = abs((self.z[port] - z0) / (self.z[port] + z0))
        return math.inf if g >= 1 else (1 + g) / (1 - g)

    @property
    def peak(self):
        """(gain dBi, elevation, azimuth) of the main lobe."""
        t, p, g = self.pattern[self.pattern[:, 2].argmax()]
        return float(g), float(90 - t), float(p)

    def gain(self, elevation, azimuth=None):
        """Gain at an elevation; azimuth=None takes the best azimuth at that elevation."""
        def one(az):
            c = self.pattern[np.isclose(self.pattern[:, 1], az)]
            if not len(c):
                raise ValueError(f"azimuth {az} is not in the pattern")
            return float(np.interp(90 - elevation, c[:, 0], c[:, 2]))
        return max(map(one, np.unique(self.pattern[:, 1]))) if azimuth is None else one(azimuth % 360)

    @property
    def front_to_back(self):
        """Peak minus the gain at the same elevation, 180 degrees away in azimuth."""
        g, el, az = self.peak
        return g - self.gain(el, az + 180)

    @property
    def wire_efficiency(self):
        """Share of the input power not lost in wires and loads. Ground loss is not in here."""
        return 1 - self.p_loss / self.p_in

    @property
    def sky_fraction(self):
        """Share of the input power that reaches the far field (over ground, the rest warms the soil)."""
        t, p = np.unique(self.pattern[:, 0]), np.unique(self.pattern[:, 1])
        if len(p) < 8:
            raise ValueError("needs the full pattern")
        g = 10 ** (self.pattern[:, 2].reshape(len(p), len(t)) / 10)
        return float(np.trapezoid(g.mean(axis=0) * np.sin(np.radians(t)), np.radians(t)) / 2)

    def report(self, z0=50):
        g, el, az = self.peak
        lines = [f"{self.title} | {self.freq:g} MHz | ground: {self.ground} | solver: {self.solver}"]
        for i, z in enumerate(self.z):
            lines.append(f"  feed {i + 1}: {z.real:.1f} {z.imag:+.1f}j ohm, SWR {self.swr(z0, i):.2f} ({z0:g} ohm)")
        lines.append(f"  peak gain {g:.2f} dBi at {el:.0f} deg elevation, {az:.0f} deg azimuth; "
                     f"front-to-back {self.front_to_back:.1f} dB")
        lines.append("  best gain at elevation: " + ", ".join(f"{e} deg {self.gain(e):.1f}" for e in (5, 10, 15, 25, 45)))
        lines.append(f"  wire/load efficiency {100 * self.wire_efficiency:.1f}%, "
                     f"radiated to the far field {100 * self.sky_fraction:.0f}%")
        return "\n".join(lines)


class Model:
    def __init__(self, title, freq, ground="average", max_freq=None):
        """ground: a name in GROUNDS, (permittivity, S/m), "perfect", or "free space".
        max_freq: the highest frequency you will sweep to; it sets the segment length."""
        self.title, self.freq, self.max_freq = title, freq, max_freq or freq
        if isinstance(ground, str) and ground not in GROUNDS and ground not in ("perfect", "free space"):
            raise ValueError(f"unknown ground {ground!r}; use {', '.join(GROUNDS)}, perfect, free space or (er, S/m)")
        self.ground = ground
        self.wires, self.sources, self.loads, self.lines = [], [], [], []

    # ---- building -------------------------------------------------------------------------------
    @property
    def soil(self):
        return GROUNDS.get(self.ground) if isinstance(self.ground, str) else tuple(self.ground)

    @property
    def buried(self):
        return any(min(w.a[2], w.b[2]) < 0 for w in self.wires)

    def _tag(self, name):
        for i, w in enumerate(self.wires, 1):
            if w.name == name:
                return i, w
        raise KeyError(f"no wire named {name!r}")

    def wire(self, name, a, b, radius=None, awg=None, segs=None, sigma=COPPER):
        """A straight wire. Wires join only where their ends coincide. sigma=None is lossless."""
        if any(w.name == name for w in self.wires):
            raise ValueError(f"two wires named {name!r}")
        if (radius is None) == (awg is None):
            raise ValueError("give either radius (m) or awg")
        a, b = tuple(map(float, a)), tuple(map(float, b))
        if a[2] * b[2] < 0:
            raise ValueError(f"{name}: crosses the soil surface; split it into two wires at z = 0")
        if segs is None:
            wavelength = C / self.max_freq
            if min(a[2], b[2]) < 0 and self.soil:       # waves are shorter in soil
                er, s = self.soil
                wavelength /= abs(np.sqrt(er - 1j * s * 59.96 * wavelength))
            segs = max(1, math.ceil(math.dist(a, b) / (wavelength / 40)))
            segs += 1 - segs % 2
        self.wires.append(Wire(name, a, b, radius or awg_radius(awg), segs, sigma))
        return self

    def tubing(self, name, center, direction, sections, sigma=ALUMINUM):
        """A symmetric telescoping element. sections: (length, radius) from the centre outwards, one side.
        The middle piece takes the plain name, so source(name) feeds the centre."""
        c, u = np.array(center, float), np.array(direction, float) / np.linalg.norm(direction)
        x, r = sections[0]
        self.wire(name, c - u * x, c + u * x, radius=r, sigma=sigma)
        for i, (length, r) in enumerate(sections[1:], 2):
            for side, s in (("+", 1), ("-", -1)):
                self.wire(f"{name}{side}{i}", c + s * u * x, c + s * u * (x + length), radius=r, sigma=sigma)
            x += length
        return self

    def radials(self, name, center, n, length, droop=0.0, start=0.0, **kw):
        """n evenly spaced radials from center; droop lowers the outer ends (m)."""
        x, y, z = center
        for k in range(n):
            t = math.radians(start) + 2 * math.pi * k / n
            h = math.sqrt(length ** 2 - droop ** 2)
            self.wire(f"{name}{k + 1}", center, (x + h * math.cos(t), y + h * math.sin(t), z - droop), **kw)
        return self

    def source(self, wire, at=0.5, volts=None, amps=None):
        """Feed a wire at a fraction of its length from end a. For phased arrays give amps
        (complex) on every source and the drive voltages are solved for."""
        self.sources.append((wire, at, volts, amps))
        return self

    def load(self, wire, at=0.5, z=None, r=0.0, l=0.0, c=0.0, parallel=False):
        """A fixed impedance z (ohm), or R (ohm), L (H), C (F) in series, or in parallel for a trap."""
        self.loads.append((wire, at, z, r, l, c, parallel))
        return self

    def line(self, wire1, wire2, z0, length=None, at1=0.5, at2=0.5, crossed=False):
        """Lossless transmission line; length is electrical (m), default the straight distance."""
        self.lines.append((wire1, at1, wire2, at2, z0, length, crossed))
        return self

    # ---- deck -----------------------------------------------------------------------------------
    def _seg(self, name, at, k):
        tag, w = self._tag(name)
        n = w.segs * k
        return tag, min(n, int(at * n) + 1)

    def deck(self, freq=None, rp=None, k=1, volts=None):
        """NEC card text. Opens in 4nec2, xnec2c and EZNEC; buried wires need NEC-4 or later there."""
        f = freq or self.freq
        out = [f"CM {self.title}", "CE"]
        for i, w in enumerate(self.wires, 1):
            xyz = " ".join(f"{v:.6f}" for v in w.a + w.b)
            out.append(f"GW {i} {w.segs * k} {xyz} {w.radius:.6g}")
        grounded = self.ground != "free space"
        touches = any(abs(z) < 1e-9 for w in self.wires for z in (w.a[2], w.b[2]))
        out.append("GE -1" if self.buried else f"GE {int(grounded and touches)}")
        for i, w in enumerate(self.wires, 1):
            if w.sigma:
                out.append(f"LD 5 {i} 0 0 {w.sigma:g}")
        for name, at, z, r, l, c, parallel in self.loads:
            tag, s = self._seg(name, at, k)
            vals = f"4 {tag} {s} {s} {complex(z).real:g} {complex(z).imag:g}" if z is not None \
                else f"{int(parallel)} {tag} {s} {s} {r:g} {l:g} {c:g}"
            out.append("LD " + vals)
        if self.ground == "perfect":
            out.append("GN 1")
        elif grounded:
            out.append("GN 2 0 0 0 {:g} {:g}".format(*self.soil))
        for i, (name, at, v, _) in enumerate(self.sources):
            v = complex(volts[i] if volts is not None else 1 if v is None else v)
            tag, s = self._seg(name, at, k)
            out.append(f"EX 0 {tag} {s} 0 {v.real or 1e-12:.8g} {v.imag:.8g}")
        for n1, a1, n2, a2, z0, length, crossed in self.lines:
            (t1, s1), (t2, s2) = self._seg(n1, a1, k), self._seg(n2, a2, k)
            out.append(f"TL {t1} {s1} {t2} {s2} {-z0 if crossed else z0} {length or 0} 0 0 0 0")
        out += [f"FR 0 1 0 0 {f:.6f} 0", rp or "XQ", "EN"]
        return "\n".join(out) + "\n"

    # ---- solving --------------------------------------------------------------------------------
    def _run(self, text, solver):
        if solver == "nec2c" and self.buried:
            raise SolverError("NEC-2 cannot model buried wires; use momwire")
        return run_deck(text, solver, buried=self.buried)

    def solve(self, freq=None, solver="momwire", step=(1, 5), k=1):
        """step: pattern resolution in degrees (elevation, azimuth); None skips the pattern."""
        if not self.sources:
            raise ValueError("the model has no source")
        f = freq or self.freq
        volts = None
        if any(s[3] is not None for s in self.sources):
            if any(s[3] is None for s in self.sources):
                raise ValueError("give amps on every source or on none")
            n = len(self.sources)
            y = np.array([self._run(self.deck(f, None, k, np.eye(n)[j]), solver)["amps"] for j in range(n)]).T
            volts = np.linalg.solve(y, [s[3] for s in self.sources])
        rp = None
        if step:
            nt = round((180 if self.ground == "free space" else 90) / step[0]) + 1
            rp = f"RP 0 {nt} {round(360 / step[1])} 1000 0 0 {step[0]} {step[1]}"
        text = self.deck(f, rp, k, volts)
        o = self._run(text, solver)
        g = self.ground if isinstance(self.ground, str) else "er {:g}, {:g} S/m".format(*self.ground)
        return Result(f, o["z"], o["pattern"], o["p_in"], o["p_loss"], self.title, g, solver, text, o["volts"])

    def sweep(self, start, stop, n=21, solver="momwire", step=None):
        """Results at n frequencies, impedance only unless step is given."""
        if stop > self.max_freq * 1.1:
            raise ValueError("set max_freq when you create the model so the segments suit the top of the sweep")
        with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as ex:
            return list(ex.map(lambda f: self.solve(f, solver, step), np.linspace(start, stop, n)))

    # ---- checks ---------------------------------------------------------------------------------
    def problems(self):
        """Geometry mistakes a solver would accept silently."""
        out, lam = [], C / self.max_freq
        for w in self.wires:
            d = w.length / w.segs
            if d > lam / 10:
                out.append(f"{w.name}: segments are {d / lam:.2f} wavelengths long; add segments")
            if d < 2 * w.radius:
                out.append(f"{w.name}: segments are shorter than the wire diameter; use fewer")
            if self.ground != "free space" and 0 < min(w.a[2], w.b[2]) < w.radius:
                out.append(f"{w.name}: closer to the ground than its own radius")
            if self.soil and not self.buried and 0 in (w.a[2], w.b[2]):
                out.append(f"{w.name}: ends on real soil with nothing buried, so the ground connection "
                           "loss is not realistic; add radials or a rod")
        for i, p in enumerate(self.wires):
            for q in self.wires[i + 1:]:
                joined = min(math.dist(e, f) for e in (p.a, p.b) for f in (q.a, q.b)) < 1e-4
                gap = _gap(p, q)
                if not joined and gap < p.radius + q.radius:
                    out.append(f"{p.name} and {q.name} touch or cross but share no end, so they are not connected")
        return out

    def verify(self):
        """Text verdict from three checks: power balance, twice the segments, and NEC-2."""
        out, ok = [], True
        for p in self.problems():
            ok = False
            out.append(f"CHECK geometry: {p}")
        base = self.solve()

        def compare(label, other, tol=0.05, note=""):
            nonlocal ok
            dg = other.peak[0] - base.peak[0]
            dz = max(abs(a - b) / abs(a + 50) for a, b in zip(base.z, other.z))
            good = abs(dg) <= 0.3 and dz <= tol
            ok &= good
            z = ", ".join(f"{v.real:.1f}{v.imag:+.1f}j" for v in other.z)
            out.append(f"{'PASS' if good else 'CHECK'} {label}: gain {dg:+.2f} dB, feed {z} ohm{'' if good else note}")

        if not self.buried and (self.ground in ("free space", "perfect") or
                                all(z > 0 for w in self.wires for z in (w.a[2], w.b[2]))):
            free = base
            if self.ground not in ("free space", "perfect"):
                twin = Model(self.title, self.freq, "free space", self.max_freq)
                twin.wires, twin.sources, twin.loads, twin.lines = self.wires, self.sources, self.loads, self.lines
                free = twin.solve(step=(2, 5))
            db = 10 * math.log10(free.sky_fraction / free.wire_efficiency)
            ok &= abs(db) <= 0.2
            out.append(f"{'PASS' if abs(db) <= 0.2 else 'CHECK'} power balance: {db:+.2f} dB")
        compare("twice the segments", self.solve(k=2))
        if self.buried:
            out.append("NOTE buried wires: NEC-2 has no second opinion. Against published NEC-4 results this solver "
                       "was within 0.4 dB with 16 or more radials and up to 1.4 dB lower with 4 (see README)")
        else:
            compare("NEC-2 second opinion", self.solve(solver="nec2c"), 0.08,
                    " (expected with telescoping tubing, wires very near the soil or low over salt water, "
                    "where NEC-2 is the weaker one)")
        return "\n".join(out + ["All checks passed." if ok else "Look at the CHECK lines before relying on this."])


def _gap(p, q):
    """Shortest distance between two segments, sampled along each and solved exactly against the other."""
    def to(pt, w):
        a, d = np.array(w.a), np.subtract(w.b, w.a)
        t = np.clip((pt - a) @ d / (d @ d), 0, 1)
        return np.linalg.norm(pt - a - t[:, None] * d, axis=1).min()
    a, b, c, d = map(np.array, (p.a, p.b, q.a, q.b))
    u, v, w = b - a, d - c, a - c
    uu, uv, vv = u @ u, u @ v, v @ v
    den = uu * vv - uv ** 2
    best = min(to(np.array([a, b]), q), to(np.array([c, d]), p))
    if den > 1e-12 * uu * vv:
        s, t = (uv * (v @ w) - vv * (u @ w)) / den, (uu * (v @ w) - uv * (u @ w)) / den
        if 0 <= s <= 1 and 0 <= t <= 1:
            best = min(best, np.linalg.norm(w + s * u - t * v))
    return float(best)


def run_deck(text, solver="momwire", buried=None):
    """Run NEC card text with one FR frequency. Returns z, volts, amps, pattern, p_in, p_loss."""
    if buried is None:
        buried = bool(re.search(r"^GE\s+-1", text, re.M))
    with tempfile.TemporaryDirectory() as d:
        i, o = os.path.join(d, "a.nec"), os.path.join(d, "a.out")
        with open(i, "w") as fh:
            fh.write(text)
        if solver == "nec2c":
            cmd = [_exe("nec2c"), "-i", i, "-o", o]
        elif solver == "momwire":
            cmd = [_exe("momwire-nec42"), i, o]
        else:
            raise ValueError(f"unknown solver {solver!r}")
        env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"))
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, env=env)
        out = open(o, errors="replace").read() if os.path.exists(o) else ""
    return _parse(out, solver, (p.stdout + p.stderr).strip())


NUM = re.compile(r"[-+]?\d+\.\d+(?:E[-+]\d+)?")


def _parse(out, solver, console=""):
    i = out.find("ANTENNA INPUT PARAMETERS")
    rows = []
    for line in out[i:].splitlines()[1:] if i >= 0 else []:
        m = re.match(r"\s*\d+\s+\*?\s*\d+\s*(.*)", line)
        v = [float(x) for x in NUM.findall(m.group(1))] if m else []
        if len(v) == 9:
            rows.append(v)
        elif rows:
            break
    if not rows:
        raise SolverError(f"{solver} gave no result: {(console or out)[-600:]}")
    pat = []
    j = out.find("RADIATION PATTERNS")
    for line in out[j:].splitlines()[1:] if j >= 0 else []:
        m = re.match(r"\s*(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s", line)
        if m:
            t, p, *_, g = map(float, m.groups())
            pat.append((t, p, g))
        elif pat:
            break
    m = re.search(r"(?:STRUCTURE|WIRE) LOSS\s*=\s*(\S+)", out)
    return {"z": [complex(r[4], r[5]) for r in rows], "volts": [complex(r[0], r[1]) for r in rows],
            "amps": [complex(r[2], r[3]) for r in rows], "p_in": sum(r[8] for r in rows),
            "p_loss": float(m.group(1)) if m else math.nan,
            "pattern": np.array(pat) if pat else np.empty((0, 3))}


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: antenna.py model.nec [momwire|nec2c]   (one frequency per file)")
    res = run_deck(open(sys.argv[1]).read(), *sys.argv[2:])
    for feed in res["z"]:
        print(f"feed {feed.real:.2f} {feed.imag:+.2f}j ohm")
    if len(res["pattern"]):
        th, ph, dbi = res["pattern"][res["pattern"][:, 2].argmax()]
        print(f"peak gain {dbi:.2f} dBi at theta {th:g}, phi {ph:g}")
