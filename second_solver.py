"""Recompute, with mom.py, the results NEC-2 gets wrong, and write them into classic.json. Run after gen4.py and add_az.py:
python3 second_solver.py   (a few minutes, needs scipy). Results already done are skipped. It covers:
- vertical and Rybakov, radials on the ground over salt water: NEC-2's ground table is stored every 0.02 wavelength (0.4 m on 20 m)
  and can't follow fields that change within the 6 cm skin depth of salt water
- vertical, radials on the ground over soil: NEC-2 converges very slowly there and overstates the loss, most with 2 radials
- vertical at 8 ft: with radials this steep NEC-2 creates power (8 radials on 10 m over perfect ground radiate 125% of the input)"""
import os, sys, json, numpy as np
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import loop
from mom import Ground, Antenna
H = 0.0038   # radial height, m. At this height mom.py gives 90/51/40/38 ohm for N6LF's 4/8/16/32 on-ground radials (measured 90/52/41/38)
SOIL = {'poor': (5, 0.001), 'avg': (13, 0.005), 'good': (20, 0.03), 'salt': (81, 5.0)}; SEG = 0.2
BANDF = {'40m': 7.15, '30m': 10.12, '20m': 14.15, '17m': 18.1, '15m': 21.2, '12m': 24.94, '10m': 28.4}
def groups(w, nrad):   # first two wires are the vertical; the rest are `nrad` identical radials, rotated copies of each other
    per = (len(w) - 2) // nrad
    return [(x[:3], x[3:6], x[6], -1 - i, 0) if i < 2 else (x[:3], x[3:6], x[6], 1 + (i - 2) % per, (i - 2) // per) for i, x in enumerate(w)]
def lower(w): return [[H if i in (2, 5) and v <= 0.0061 else v for i, v in enumerate(x)] for x in w]
def trim(w, nrad, f, soil, tab):   # whip length for X = 0 over this soil
    def at(top): return w[:1] + [w[1][:5] + [round(top, 3)] + w[1][6:]] + w[2:]
    def X(top): return Antenna(groups(at(top), nrad), f, *soil, SEG, tab=tab).Z.imag
    a = w[1][5]; xa = X(a); b = a * 1.03; xb = X(b)
    for _ in range(8):
        if abs(xb) < 1: break
        a, xa, b = b, xb, b - xb * (b - a) / (xb - xa); xb = X(b)
    if abs(xb) >= 1: raise RuntimeError(f'no resonance at {f} MHz with {nrad} radials')
    return at(b)
def result(m):
    """the same fields, on the same angle grid, as analyse() in gen4.py plus add_az.py"""
    db = lambda g: 10 * np.log10(np.maximum(g, 1e-99)); cl = lambda a: [round(max(float(v), -30), 1) for v in a]
    ph = np.arange(0, 360, 5.); th = np.arange(0, 91, 2.); G = db(m.gain(np.radians(th), np.radians(ph)))
    p = np.array([[t, q, 0, 0, G[i, j]] for j, q in enumerate(ph) for i, t in enumerate(th)])
    ph15 = max(ph, key=lambda q: loop.gat(p, 15, q)); g, el, _ = loop.best(p)
    els = sorted({2, 4, 6, 10, 14, 16, 20, 2 * int(round(float(el) / 2))} | {25, 30, 45, 60, 75}); E = db(m.gain(np.radians([90. - e for e in els]), np.radians(ph)))
    col = lambda q: cl(G[::-1, int(q % 360 / 5)])
    return dict(Z=[round(float(m.Z.real), 1), round(float(m.Z.imag), 1)], g10=round(loop.gmax_el(p, 10), 1), g15=round(loop.gmax_el(p, 15), 1), gmax=round(float(g), 1), to=int(round(el)),
                hemi=round(float(loop.hemi(p)), 3), cond=round(m.cond, 4), elA=col(ph15), elB=col(ph15 + 180), elM=cl(G.max(1)[::-1]), az=cl(G[th == 74][0]),
                azE={str(e): cl(v) for e, v in zip(els, E)}, mom=1)
def cases(D):
    for d in ('vertical', 'rybakov'):
        ns = sorted(o['k'] for o in D[d]['opts'])
        for k, g in D[d]['geos'].items():
            o = dict(zip(ns, k.split('|')))
            if (o['base'] in '08') if d == 'vertical' else (o['gnd'] == 'salt' and o['mount'] == 'ground'): yield d, k, int(o['nrad']), o['gnd'], g
def job(a):
    b, gn, todo = a; f = BANDF[b]; lam = 299.79 / f; soil = SOIL[gn]; out = []
    if not todo: return out
    W = [lower(w) for _, _, _, w in todo]; lo = min(min(x[2], x[5]) for w in W for x in w)
    tab = Ground(f, *soil, 2 * lo, 2 * max(0.36 * lam + 2.5, 13.6), 2.1 * max(0.25 * lam, 5.1), nr=120, nh=50)
    for (d, k, nrad, _), w in zip(todo, W):
        if d == 'vertical': w = trim(w, nrad, f, soil, tab)
        out.append((d, k, b, w, result(Antenna(groups(w, nrad), f, *soil, SEG, tab=tab))))
    return out
if __name__ == '__main__':
    F = os.path.join(HERE, 'classic.json'); D = json.load(open(F))
    C = [c for c in cases(D)]; raised = lambda g: min(min(x[2], x[5]) for x in g['w']) > 0.01   # raised and on-ground cases get separate tables
    todo = [(b, s, [(d, k, n, g['wb'][b]) for d, k, n, gn, g in C if gn == s and raised(g) == up and b in g['wb'] and not g['b'][b].get('mom')]) for b in BANDF for s in SOIL for up in (False, True)]
    with ProcessPoolExecutor(4) as pool: R = sum(pool.map(job, todo), [])
    for d, k, b, w, r in R:
        g = D[d]['geos'][k]; old = g['b'][b]; print(d, k, b, 'Z', old['Z'], '->', r['Z'], ' radiated', old['hemi'], '->', r['hemi'], ' dBi at 10 deg', old['g10'], '->', r['g10'])
        g['wb'][b] = w; g['b'][b] = {**old, **r}
        if b == '20m': g['w'] = w
    # near/far split: the share of launched power lost on reflection depends on band and soil, not on the mount, so take it from NEC-2's 4 ft vertical.
    # The Rybakov has no such row, so it takes the mean of its raised setups at the same wire and radial length
    share = lambda r: r['far'] / (r['hemi'] + r['far'])
    for d, k, b, _, _ in R:
        r = D[d]['geos'][k]['b'][b]; kp = k.split('|')
        if d == 'vertical': rho = np.median([share(D[d]['geos'][f'4|{kp[1]}|{n}']['b'][b]) for n in (2, 4, 8, 16, 32)])
        else:
            S = [(q.split('|')[4], share(g['b'][b])) for q, g in D[d]['geos'].items() if 'raised' in q and q.split('|')[0] == kp[0] and q.split('|')[1] == kp[1] and g['b'][b].get('far') is not None]
            rho = np.mean([x for rad, x in S if rad == kp[4]] or [x for _, x in S])   # no usable raised setup at this radial length: use the other lengths
        r['far'] = round(float(min(rho * r['hemi'] / (1 - rho), max(0, 1 - r['hemi'] - r['cond']))), 3)
    json.dump(D, open(F + '.tmp', 'w'), separators=(',', ':'), allow_nan=False); os.replace(F + '.tmp', F); print(len(R), 'results replaced')
