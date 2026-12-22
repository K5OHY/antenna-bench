# Modeling antennas

When asked in plain English to model or compare antennas, use `engine/` (see `engine/README.md`).

1. Run `sh engine/setup.sh` once, then use `engine/.venv/bin/python`.
2. Write a short script against `engine/antenna.py`, outside the repo or in `engine/out/` (ignored by git). Don't write NEC cards by hand.
3. State the assumptions you filled in: wire size, height, soil, frequency.
4. Run `verify()` before quoting numbers, and pass on any CHECK line.
5. Give feed impedance, SWR, gain, take-off angle and front-to-back, a picture from `plots.py`, and the `.nec` file (`result.deck`).

`gen4.py`, `loop.py` and `classic.json` are the public site's own NEC-2 pipeline. The engine doesn't feed them.
