"""Checks the engine against theory, an independent solver, and published NEC-4 numbers.
Run: engine/.venv/bin/python -m pytest engine -q     (needs requirements-dev.txt)"""
import math

import pytest

from antenna import C, FT, Model, run_deck


def dipole(ground="free space", solver="momwire", z=10, f=14.15, factor=0.487):
    h = factor * C / f / 2
    m = Model("dipole", f, ground).wire("d", (0, -h, z), (0, h, z), radius=1e-3, sigma=None)
    return m.source("d").solve(solver=solver)


@pytest.mark.parametrize("solver", ["momwire", "nec2c"])
def test_free_space_dipole(solver):
    r = dipole(solver=solver)
    assert r.peak[0] == pytest.approx(2.14, abs=0.05)
    assert r.z[0].real == pytest.approx(71, abs=3)
    assert abs(r.z[0].imag) < 6
    assert r.sky_fraction == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("solver", ["momwire", "nec2c"])
def test_quarter_wave_over_perfect_ground(solver):
    m = Model("monopole", 14.15, "perfect")
    m.wire("v", (0, 0, 0), (0, 0, 0.2385 * C / 14.15), radius=1e-3, segs=41, sigma=None).source("v", at=0)
    r = m.solve(solver=solver)
    assert r.peak[0] == pytest.approx(5.15, abs=0.1)
    assert r.z[0].real == pytest.approx(36, abs=2)
    assert r.sky_fraction == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("ground,z", [("very poor", 2), ("average", 2), ("good", 2), ("very poor", 10),
                                      ("average", 10), ("good", 10), ("salt water", 10)])
def test_sommerfeld_ground_agrees_between_solvers(ground, z):
    a, b = dipole(ground, z=z), dipole(ground, "nec2c", z=z)
    assert a.peak[0] == pytest.approx(b.peak[0], abs=0.15)
    assert abs(a.z[0] - b.z[0]) < 2.5
    assert a.sky_fraction < 1


def test_loss_in_salt_water_under_a_low_dipole():
    """The solvers disagree here. Judge: surface resistance of sea water (3.34 ohm at 14.15 MHz) times the
    squared perfect-ground H field, integrated over the surface, adds 1.6 ohm to the feed at 2 m."""
    def added(solver):
        return dipole("salt water", solver, z=2).z[0].real - dipole("perfect", solver, z=2).z[0].real
    assert added("momwire") == pytest.approx(1.62, rel=0.35)
    assert added("nec2c") < 0.6


def test_telescoping_element_matches_mininec():
    """NEC-2 misplaces resonance when the diameter steps; MININEC does not and is independent code."""
    from mininec.mininec import Excitation, Mininec, Wire
    parts = [(-5, -3.5, .00635), (-3.5, -1.8, .0095), (-1.8, 1.8, .0127), (1.8, 3.5, .0095), (3.5, 5, .00635)]
    wires = [Wire(2 * round(10 * (b - a) / 1.8), 0, a, 0, 0, b, 0, r) for a, b, r in parts]
    mini = Mininec(14.1, wires)
    ex = Excitation(1 + 0j)
    mini.register_source(ex, sum(w.n_segments for w in wires) // 2 - 1)
    mini.compute()
    m = Model("tubing", 14.1, "free space")
    m.tubing("e", (0, 0, 0), (0, 1, 0), [(1.8, .0127), (1.7, .0095), (1.5, .00635)], sigma=None).source("e")
    assert abs(m.solve(step=None).z[0] - ex.impedance) < 3
    assert abs(m.solve(solver="nec2c", step=None).z[0] - ex.impedance) > 15


# L. B. Cebik, "Models with Buried Radials", tests 1 and 5: 2 MHz quarter wave, copper radials 0.15 m deep, NEC-4.
# https://antenna2.github.io/cebik/content/gp/gr.html   (er, S/m, theta, radials, gain dBi)
NEC4 = [(13, .005, 67, 4, -.33), (13, .005, 67, 16, .42), (13, .005, 67, 32, .61),
        (20, .0303, 72, 4, 2.03), (20, .0303, 72, 16, 2.45), (20, .0303, 72, 32, 2.51),
        (5, .001, 62, 4, -3.87), (5, .001, 62, 16, -2.26), (5, .001, 62, 32, -1.83)]


@pytest.mark.parametrize("er,s,theta,n,gain", NEC4)
def test_buried_radials_against_published_nec4(er, s, theta, n, gain):
    pts = [(0, .15), (7.5, 0), (15, -.15), (37.47, -.15)]
    deck, tag = ["CE"], 0
    for k in range(n):
        c, q = math.cos(2 * math.pi * k / n), math.sin(2 * math.pi * k / n)
        for (r1, z1), (r2, z2), segs in zip(pts, pts[1:], (1, 1, 3)):
            tag += 1
            deck.append(f"GW {tag} {segs} {r1*c:.6f} {r1*q:.6f} {z1} {r2*c:.6f} {r2*q:.6f} {z2} .001")
    deck += ["GW 900 5 0 0 .15 0 0 36.515 .005", "GE -1", f"GN 2 0 0 0 {er} {s}"]
    deck += [f"LD 5 {t} 0 0 5.8e7" for t in range(1, tag + 1)]
    deck += ["EX 0 900 1 0 1 0", "FR 0 1 0 0 2 0", f"RP 0 1 1 1000 {theta} 0 0 0", "EN"]
    r = run_deck("\n".join(deck) + "\n")
    assert r["pattern"][0, 2] == pytest.approx(gain, abs=1.4 if n < 16 else 0.4)


@pytest.mark.parametrize("n,ohms", [(8, 51.8), (16, 40.5), (32, 37.7)])
def test_radials_near_n6lf_measurements(n, ohms):
    """N6LF measured these on the surface (QEX 2009, 7.2 MHz); here they are 5 mm down, so expect 20 percent."""
    m = Model("N6LF", 7.2, (30, 0.015))
    m.wire("stub", (0, 0, -.005), (0, 0, 0), radius=.5e-3, segs=1)
    m.wire("v", (0, 0, 0), (0, 0, 33.5 * FT), radius=1e-3).source("v", at=0)
    m.radials("r", (0, 0, -.005), n, 33 * FT, radius=.5e-3, segs=20)
    assert m.solve(step=None).z[0].real == pytest.approx(ohms, rel=0.2)


def test_phased_verticals_get_the_requested_currents():
    m = Model("cardioid", 7.15, "perfect")
    for name, x in (("back", -5.24), ("front", 5.24)):
        m.wire(name, (x, 0, 0), (x, 0, 10), awg=12)
    m.source("back", at=0, amps=1).source("front", at=0, amps=-1j)
    r = m.solve()
    assert r.volts[0] / r.z[0] == pytest.approx(1, abs=1e-4)
    assert r.volts[1] / r.z[1] == pytest.approx(-1j, abs=1e-4)
    assert r.peak[2] == 0 and r.front_to_back > 25


def test_load_and_line_agree_between_solvers():
    m = Model("loaded pair", 14.15, "average")
    for name, x in (("a", 0), ("b", 3)):
        m.wire(name, (x, -4, 10), (x, 4, 10), awg=12)
    m.load("a", 0.25, r=2, l=2e-6).load("a", 0.75, r=2, l=2e-6).line("a", "b", 450, crossed=True).source("a")
    a, b = m.solve(), m.solve(solver="nec2c")
    assert a.peak[0] == pytest.approx(b.peak[0], abs=0.2)
    assert abs(a.z[0] - b.z[0]) / abs(a.z[0]) < 0.05
    assert a.wire_efficiency == pytest.approx(b.wire_efficiency, abs=0.01)


def test_mistakes_are_reported():
    m = Model("cross", 14.15, "average")
    m.wire("a", (0, -5, 10), (0, 5, 10), awg=14).wire("b", (-5, 0, 10), (5, 0, 10), awg=14)
    assert any("not connected" in p for p in m.problems())
    with pytest.raises(ValueError, match="crosses the soil"):
        m.wire("c", (0, 0, -1), (0, 0, 1), awg=14)
    with pytest.raises(ValueError, match="unknown ground"):
        Model("x", 7, "swamp")
