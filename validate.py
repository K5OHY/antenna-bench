"""Sanity checks for the NEC pipeline (gen4.py + loop.py). Run: python3 validate.py"""
import numpy as np
import os, sys
__file__ = os.path.abspath(__file__)
exec(open(os.path.join(os.path.dirname(__file__), 'gen4.py')).read().split("import os\nONLY")[0])
def deck_g(wires, f, ex, gline):
    d = deck(wires, f, ex)
    return '\n'.join(l for l in d.split('\n') if not l.startswith('GN')).replace('GE 1', 'GE 0' if gline is None else 'GE 1').replace('LD 5', (gline + '\nLD 5') if gline else 'LD 5')
rows = []
def check(name, got, want, tol):
    ok = abs(got - want) <= tol; rows.append((name, got, want, ok)); print(f"{'PASS' if ok else 'FAIL'}  {name}: {got:.3f} (expect {want} ± {tol})")
# 1. free-space half-wave dipole, thin copper wire, 14.15 MHz, trimmed: gain 2.15 dBi, R ~ 72 Ω, radiated = input
w, ex, _ = dipole20(30, 'flat', leg=trim(dipole20, 14.15, 4.7, 5.0, 30, 'flat'))
w = [(tuple(a[:2]) + (a[2] - 9.144 + 1000,), tuple(b[:2]) + (b[2] - 9.144 + 1000,), r, n) for a, b, r, n in w]   # lift far from any ground
fs = run(deck_g(w, 14.15, ex, None).replace('RP 0 46 72 1000 0 0 2 5 0 0', 'RP 0 91 72 1000 0 0 2 5 0 0'))
p = fs['pat']; g = 10 ** (p[:, 4] / 10); th = np.radians(p[:, 0])
wgt = np.sin(th) * np.radians(2) * np.radians(5); wgt[(p[:, 0] == 0) | (p[:, 0] == 180)] *= 0.5
sphere = (g * wgt).sum() / (4 * np.pi)
check('free-space dipole peak gain, dBi', p[:, 4].max(), 2.13, 0.1)
check('free-space dipole feed R, ohm', fs['Z'].real, 72, 6)
check('free-space power balance: radiated/(input - wire loss)', sphere / (1 - fs['Ploss'] / fs['Pin']), 1.0, 0.02)
# 2. same dipole 30 ft over PERFECT ground: hemisphere integral (loop.hemi) must equal 1 - wire loss
w2, ex2, _ = dipole20(30, 'flat', leg=trim(dipole20, 14.15, 4.7, 5.0, 30, 'flat'))
pg = run(deck(w2, 14.15, ex2).replace('GN 2 0 0 0 13 0.005', 'GN 1'))
check('perfect-ground power balance (hemi / (1 - wire loss))', loop.hemi(pg['pat']) / (1 - pg['Ploss'] / pg['Pin']), 1.0, 0.02)
# 3. quarter-wave vertical over perfect ground: R ~ 36 Ω, peak ~ 5.15 dBi at the horizon
lam = 299.79 / 14.15; L = 0.25 * lam * 0.97
vw = [W((0, 0, 0), (0, 0, G), n=1), W((0, 0, G), (0, 0, L))]
vp = run(deck(vw, 14.15, (1, 1)).replace('GN 2 0 0 0 13 0.005', 'GN 1'))
check('quarter-wave over perfect ground, feed R, ohm', vp['Z'].real, 36, 4)
check('quarter-wave over perfect ground, peak dBi', vp['pat'][:, 4].max(), 5.15, 0.2)
# 4. every library design, default build, 20 m, over perfect ground: power in must equal power radiated + wire loss
for d in DESIGNS:
    o = {x[0]: x[4] for x in d['opts']}
    w, ex, _ = d['bandbuild'](o, '20m') if d.get('perband') else d['build'](o)
    r = run(deck(w, 14.15, ex, tl=_.get('tl') or ()).replace(f"GN 2 0 0 0 {GND[0]} {GND[1]}", 'GN 1'))
    tol = 0.05 if d['id'] == 'marauder' else 0.03   # 2000-ohm end feed + wires ending 1 ft from the other whip: NEC-2 balances to ~4% (0.2 dB)
    check(f"{d['id']}: power balance over perfect ground", loop.hemi(r['pat']) / (1 - r['Ploss'] / r['Pin']), 1.0, tol)
# 5. on-ground radials vs N6LF's field measurements (QEX 2009, 7.2 MHz, soil 15 mS/m eps 30, 33 ft radials on the ground)
def onground(n, f=7.2, Lr=33 * FT):
    w = [W((0, 0, HG), (0, 0, HG + G), 1e-3, n=1), W((0, 0, HG + G), (0, 0, HG + 0.245 * 299.79 / f), 1e-3)]
    w += [W((0, 0, HG), (Lr * np.cos(2 * np.pi * k / n), Lr * np.sin(2 * np.pi * k / n), HG), 1e-3) for k in range(n)]
    return run(deck(w, f, (1, 1), gnd=(30, 0.015)))
for n, meas in ((4, 89.8), (8, 51.8), (16, 40.5), (32, 37.7)):
    check(f"on-ground radials, {n} radials: feed R vs N6LF measured", onground(n)['Z'].real, meas, 0.12 * meas)
# 6. L.B. Cebik's 44 ft doublet at 66 ft over average ground (The Expanded Lazy-H, table for the single wire): peak gain and feed R
for f, gc in ((28.5, 10.5), (24.9, 10.4), (21.2, 9.0), (18.1, 8.6), (14.15, 7.7), (10.1, 7.6), (7.15, 7.0)):
    r = run(deck(*(lambda b: (b[0], f, b[1]))(doublet(44, 66, 'flat'))))
    check(f"Cebik 44 ft doublet at 66 ft, {f} MHz: peak dBi", r['pat'][:, 4].max(), gc, 0.15)
r = run(deck_g([(a[:2] + (1000.,), b[:2] + (1000.,), rr, n) for a, b, rr, n in edz_band(dict(len='edz', h=40), '10m')[0]], 28.4, (1, 1), None).replace('RP 0 46 72 1000 0 0 2 5 0 0', 'RP 0 91 72 1000 0 0 2 5 0 0'))
check('free-space extended double Zepp, peak dBi (Cebik, The EDZ Family: 4.85)', r['pat'][:, 4].max(), 4.85, 0.2)
# Cebik's Expanded Lazy-H at 44 and 66 ft over average ground (same article): 44 ft wires 22 ft apart, 11 ft phasing lines, 450 ohm (VF 0.95) for the feed impedance
PHL['cebik'] = (450, 0.95, 0.0)
for f, gc, zc in ((28.5, 15.1, 65 + 425j), (24.9, 14.6, None), (21.2, 12.5, None), (18.1, 10.9, 45 - 125j), (14.15, 9.0, 385 - 395j), (10.1, 8.1, None), (7.15, 6.4, None)):
    BANDF['t'] = f; w, ex, i = lazy_band(dict(ver='exp', h=66, pl='cebik'), 't'); r = run(deck(w, f, ex, tl=i['tl']))
    check(f"Cebik expanded Lazy-H at 66 ft, {f} MHz: peak dBi", r['pat'][:, 4].max(), gc, 0.15)
    check(f"  same: junction |Z| from line math vs NEC line cards", abs(i['Z']) / abs(r['Z']), 1.0, 0.03)
    if zc: check("  same: SWR of our junction impedance against Cebik's (1 = identical)", (lambda g: (1 + g) / (1 - g))(abs((i['Z'] - zc) / (i['Z'] + zc.conjugate()))), 1.0, 0.7)
# 7. every doublet is as long as its label says
for L_, sh in ((44, 'whip'), (44, 'flat'), (66, 'invv'), (135, 'flat')):
    check(f"doublet {L_} ft {sh}: wire in the model, ft", sum(np.linalg.norm(np.subtract(b, a)) for a, b, *_ in doublet(L_, 60, sh)[0]) / FT, L_, 0.05)
# 8. random-wire vertical: every length is as long as its label says, and balances power
for L_ in next(x[2] for d in DESIGNS if d['id'] == 'rybakov' for x in d['opts'] if x[0] == 'len'):
    w, ex, _ = ryb_band(dict(len=L_, mount='raised', nrad=1, rad=16.6), '20m')
    check(f"random-wire vertical {L_} ft: wire in the model, ft", (w[1][1][2] - w[0][0][2]) / FT, L_, 0.05)
    r = run(deck(w, 14.15, ex).replace(f"GN 2 0 0 0 {GND[0]} {GND[1]}", 'GN 1'))
    check(f"random-wire vertical {L_} ft: power balance over perfect ground", loop.hemi(r['pat']) / (1 - r['Ploss'] / r['Pin']), 1.0, 0.03)
for L_ in (3, 11):   # short radials
    w, ex, _ = ryb_band(dict(len=17.5, mount='raised', nrad=1, rad=L_), '20m'); check(f"random-wire vertical, {L_} ft radial: length in the model, ft", np.linalg.norm(np.subtract(w[2][1], w[2][0])) / FT, L_, 0.05)
    r = run(deck(w, 14.15, ex).replace(f"GN 2 0 0 0 {GND[0]} {GND[1]}", 'GN 1')); check("  same: power balance over perfect ground", loop.hemi(r['pat']) / (1 - r['Ploss'] / r['Pin']), 1.0, 0.03)
# 9. mom.py (our second solver) replaces NEC-2 for the vertical on the ground and at 8 ft, and for the Rybakov's ground radials over salt water. Check the solver, then the stored results
import json, second_solver as SG
from mom import Antenna
STORE = json.load(open(os.path.join(HERE, 'classic.json')))
def second(w, nrad, f, soil, seg=0.25): return Antenna(SG.groups([list(a) + list(b) + [r, n] for a, b, r, n in w], nrad), f, *soil, seg)
m = second(vbuild(4, 4, 14.15, leg=5.0)[0], 4, 14.15, (1, 1e7)); check('second solver: power balance over near-perfect ground', m.hemi() + m.cond, 1.0, 0.02)
for n, meas in ((4, 89.8), (8, 51.8), (16, 40.5), (32, 37.7)):
    w = [W((0, 0, SG.H), (0, 0, SG.H + G), 1e-3), W((0, 0, SG.H + G), (0, 0, SG.H + 0.245 * 299.79 / 7.2), 1e-3)] + [W((0, 0, SG.H), (33 * FT * np.cos(2 * np.pi * k / n), 33 * FT * np.sin(2 * np.pi * k / n), SG.H), 1e-3) for k in range(n)]
    check(f"second solver, on-ground radials, {n} radials: feed R vs N6LF measured", second(w, n, 7.2, (30, 0.015)).Z.real, meas, 0.05 * meas)
for soil in ('avg', 'salt'):
    w, ex, _ = vbuild(4, 2, 14.15, leg=5.0); m = second(w, 2, 14.15, GROUNDS[soil]); r = run(deck(w, 14.15, ex, gnd=GROUNDS[soil]))
    check(f"raised vertical, {soil}: second solver vs NEC-2, feed R", m.Z.real / r['Z'].real, 1.0, 0.03)
    check("  same: gain at 20 deg, dB apart", 10 * np.log10(m.gain(np.radians([70]), np.radians(np.arange(0, 360, 10))).max()) - loop.gmax_el(r['pat'], 20), 0, 0.15)
# 2 radials on salt water by hand: each radial is an open quarter-wave line over the sea; series R per metre from Carson's ground return with complex depth.
# Compare with the model's loss resistance: feed R times the share that is neither radiated, lost on reflection nor lost in the wire
for b in ('40m', '20m', '10m'):
    f = BANDF[b]; w_ = 2e6 * np.pi * f; dc = 1 / np.sqrt(1j * w_ * 4e-7 * np.pi * 5.0)
    zs = 1j * w_ * 2e-7 * np.log(2 * (SG.H + dc) / 1e-3); yp = 1j * w_ * 2 * np.pi * 8.854e-12 / np.log(2 * SG.H / 1e-3); by_hand = (np.sqrt(zs / yp) / np.tanh(np.sqrt(zs * yp) * 0.25 * 299.79 / f)).real / 2
    r = STORE['vertical']['geos']['0|salt|2']['b'][b]
    check(f'2 radials on salt water, {b}: ground loss resistance, stored vs by hand', r['Z'][0] * (1 - r['hemi'] - r['far'] - r['cond']), by_hand, 0.15 * by_hand)
m = second(vbuild(8, 8, 28.4, leg=2.0)[0], 8, 28.4, (1, 1e7)); check('second solver, vertical at 8 ft, 8 radials on 10 m: power balance over near-perfect ground (NEC-2: 1.25)', m.hemi() + m.cond, 1.0, 0.02)
for d, k, n, gn, g in SG.cases(STORE):
    if k not in ('0|salt|2', 'salt|25|ground|1|16.6', 'salt|17.5|ground|1|3', '0|avg|2', '8|avg|8'): continue
    for b in ('40m', '15m') if 'salt' in k else ('40m', '10m'):
        m = Antenna(SG.groups(g['wb'][b], n), SG.BANDF[b], *SG.SOIL[gn], 0.1); r = SG.result(m)   # half the segment length used for the stored results
        check(f"{d} {k} {b}: stored gain at 10 deg vs a finer model", g['b'][b]['g10'], r['g10'], 0.15); check("  same: stored share radiated", g['b'][b]['hemi'], r['hemi'], 0.015)
left = [(k, b) for d, k, n, gn, g in SG.cases(STORE) for b, r in g['b'].items() if not r.get('mom')]
check('results that need the second solver but still come from NEC-2 (run second_solver.py)', len(left), 0, 0)
# 10. the page asks for the data file it was built with (a stale version would let browsers mix a new page with old data)
import hashlib, re
bad_ = len(re.findall(r'NaN|Infinity', open(os.path.join(HERE, 'classic.json')).read())); check("classic.json has no NaN or Infinity (browsers reject the whole file, Python doesn't)", bad_, 0, 0)
h_ = hashlib.sha256(open(os.path.join(HERE, 'classic.json'), 'rb').read()).hexdigest()[:10]
v_ = re.search(r"const DATA_V='(\w+)'", open(os.path.join(HERE, 'index.html')).read()).group(1)
print(f"data version in index.html: {v_}, classic.json: {h_}"); check("index.html DATA_V matches classic.json (set it to the second value)", float(v_ == h_), 1.0, 0)
print(f"\n{sum(r[3] for r in rows)}/{len(rows)} checks passed")
sys.exit(0 if all(r[3] for r in rows) else 1)
