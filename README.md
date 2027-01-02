# K5OHY Antenna Bench

A library of popular portable HF antennas modeled in NEC-2: dipoles, doublets, the extended double Zepp, the Lazy-H, end-feds, quarter-wave verticals, loops, the half-square and delta loop, vertical arrays, the Rybakov, and KJ6ER's Challenger and Marauder.

Each antenna lets you change height, length, radials, ground and feed line, then shows the elevation and azimuth patterns, the feed-point impedance, and where the transmitter power goes (feed line, balun, tuner, ground, wire). You can download every model for MMANA-GAL or NEC, or open it in Sommerwire.

**Live site:** https://k5ohy.github.io/antenna-bench/

## How the numbers are made

- The antenna results come from `nec2c` (NEC-2) over Sommerfeld real ground, with average ground of εr 13 and 5 mS/m unless you pick another.
- The feed line, balun and tuner are worked out in the browser from the NEC feed-point impedance.
- Radials lying on the ground are modeled 6 mm above the soil. That height was calibrated to N6LF's measured on-ground radial data (QEX, 2009).
- NEC-2 is wrong for radials that close to salt water, for the vertical's radials on any ground, and for the vertical at 8 ft. Those results come from `mom.py`, a second solver that matches NEC-2 at 4 ft and N6LF's measurements on soil.
- `validate.py` runs the model checks: a free-space dipole, a quarter-wave over perfect ground, the power balance of every design, and the N6LF radial measurements. It exits with an error if any check fails.

## Files

| File | What it is |
|---|---|
| `index.html` | The whole site, a single page |
| `classic.json` | Precomputed NEC results for every design, option and band |
| `gen4.py` | Builds the NEC models and writes `classic.json` (needs `nec2c` and numpy) |
| `loop.py` | NEC deck writer and output parser used by `gen4.py` |
| `add_az.py` | Adds azimuth cuts at more elevation angles; run after `gen4.py` |
| `mom.py` | Second antenna solver, written for wires a few mm above salt water (needs scipy) |
| `second_solver.py` | Replaces the results NEC-2 gets wrong in `classic.json` using `mom.py`; run last, after `gen4.py` and `add_az.py` |
| `validate.py` | Model sanity checks |

After any change to `classic.json`, run `validate.py`: it prints the value to put in `DATA_V` in `index.html`, so browsers fetch the new data.

To regenerate one design, run `ONLY=dipole python3 gen4.py`. Set `NEC2C=/path/to/nec2c` if `nec2c` is not on your PATH.

## Credits

The Challenger, Marauder and PERformer dimensions come from Greg Mihran KJ6ER's published plans at https://kj6er.net/. The reading list links L. B. Cebik's articles and N6LF's radial studies.

Videos: [Tim - K5OHY on YouTube](https://www.youtube.com/channel/UCIC-2zaArxsTio30uCLK5nA)

MIT License.
