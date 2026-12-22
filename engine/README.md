# Antenna engine

Models any wire antenna from a description: dipoles, Yagis, verticals with elevated or buried radials, loops, phased arrays, anything made of straight wires. It gives feed impedance, SWR, gain, front-to-back, pattern pictures, and a NEC file to open in other programs. It's meant to be driven by asking Claude in plain English, but it's ordinary Python.

## Set up

`sh engine/setup.sh` installs both solvers on Linux or macOS. Run models with `engine/.venv/bin/python`.

```python
from antenna import Model
m = Model("20 m dipole at 33 ft", freq=14.15, ground="average")
m.wire("dipole", (0, -5.03, 10), (0, 5.03, 10), awg=14)
m.source("dipole")
print(m.solve().report())
print(m.verify())
```

`examples/yagi_435.py` tunes a 5-element 435 MHz Yagi, then checks and plots it. `antenna.py model.nec` runs a NEC file with one frequency in it.

## Two solvers

[momwire](https://github.com/stevenmburns/momwire) does the work, and classic NEC-2 (`nec2c`) gives the second opinion. Both use Sommerfeld ground. momwire is the default because it did better wherever the two disagreed:

| Case | momwire | NEC-2 | Reference |
| --- | --- | --- | --- |
| 14.1 MHz telescoping element, 3 tube sizes, free space, feed reactance | −54 Ω | −25 to −33 Ω | MININEC: −55 Ω |
| Vertical, 4 radials 2 cm above average soil, 10 to 80 segments per wire | 40.4 to 40.0 Ω | 46 to 43 Ω, still falling | (converges to one answer) |
| Dipole 2 m over salt water, resistance added by sea loss | 2.1 Ω | 0.4 Ω | hand calculation: 1.6 Ω |
| Radials buried in the soil | yes | not possible | |

momwire is young software, so the version is pinned and `test_antenna.py` has to pass before moving it.

## Always run `verify()`

It checks the power balance, repeats the run with twice the segments, and compares with NEC-2. It also reports wires that touch without being connected.

## How far to trust it

- **Dipoles, Yagis, loops, elevated radials:** both solvers agree within 0.15 dB from 2 m up over poor to good soil at 14 MHz.
- **Buried radials:** against [Cebik's published NEC-4 tables](https://antenna2.github.io/cebik/content/gp/gr.html) for a 2 MHz vertical, gain is within 0.4 dB with 16 or 32 radials. With 4 radials it is 0.2 to 1.4 dB lower, most over very poor soil. Feed resistance is within 15% with 16 or 32 radials, and up to 32% higher with 4.
- **Few radials lying on the soil:** no model settles this. N6LF measured 90 Ω in one session and 137 Ω in another with 4 radials.
- **Your soil** matters more than the solver, and its constants are usually a guess. Try two grounds before drawing conclusions.
- Not modeled: terrain, buildings, insulated wire, coax braid (add it as a wire), and feed line loss.

## Tests

`DEV=1 sh engine/setup.sh`, then `engine/.venv/bin/python -m pytest engine -q`.
