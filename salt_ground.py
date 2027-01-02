"""Recompute the salt-water results for radials lying on the ground (vertical, Rybakov) with mom.py, and write them into classic.json.
NEC-2 gets these wrong: its ground table is stored every 0.02 wavelength (0.4 m on 20 m) and can't follow fields that change within
the 6 cm skin depth of salt water. Run after gen4.py and add_az.py:  python3 salt_ground.py   (a few minutes, needs scipy)"""
import os, sys, json, numpy as np
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import loop
from mom import Ground, Antenna
H = 0.0038   # radial height, m. At this height mom.py gives 90/51/40/38 ohm for N6LF's 4/8/16/32 on-ground radials (measured 90/52/41/38)
SALT = (81, 5.0); SEG = 0.2
BANDF = {'40m': 7.15, '30m': 10.12, '20m': 14.15, '17m': 18.1, '15m': 21.2, '12m': 24.94, '10m': 28.4}
def groups(w, nrad):   # first two wires are the vertical; the rest are `nrad` identical radials, rotated copies of each other
    per = (len(w) - 2) // nrad
    return [(x[:3], x[3:6], x[6], -1 - i, 0) if i < 2 else (x[:3], x[3:6], x[6], 1 + (i - 2) % per, (i - 2) // per) for i, x in enumerate(w)]
def lower(w): return [[H if i in (2, 5) and v <= 0.0061 else v for i, v in enumerate(x)] for x in w]
def trim(w, nrad, f, tab):   # whip length for X = 0 over salt water
    def at(top): return w[:1] + [w[1][:5] + [round(top, 3)] + w[1][6:]] + w[2:]
    def X(top): return Antenna(groups(at(top), nrad), f, *SALT, SEG, tab=tab).Z.imag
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
            if o['gnd'] == 'salt' and (o.get('base') == '0' or o.get('mount') == 'ground'): yield d, k, int(o['nrad']), g
def job(a):
    b, todo = a; f = BANDF[b]; lam = 299.79 / f; out = []
    tab = Ground(f, *SALT, 2 * H, 2 * max(0.36 * lam, 13.6), 2.1 * max(0.25 * lam, 5.1), nr=120, nh=50)
    for d, k, nrad, w in todo:
        w = lower(w)
        if d == 'vertical': w = trim(w, nrad, f, tab)
        out.append((d, k, b, w, result(Antenna(groups(w, nrad), f, *SALT, SEG, tab=tab))))
    return out
if __name__ == '__main__':
    F = os.path.join(HERE, 'classic.json'); D = json.load(open(F))
    todo = {b: [(d, k, n, g['wb'][b]) for d, k, n, g in cases(D) if b in g['wb']] for b in BANDF}
    with ProcessPoolExecutor(4) as pool: R = sum(pool.map(job, [(b, t[i::2]) for i in (0, 1) for b, t in todo.items()]), [])
    for d, k, b, w, r in R:
        g = D[d]['geos'][k]; old = g['b'][b]; print(d, k, b, 'Z', old['Z'], '->', r['Z'], ' radiated', old['hemi'], '->', r['hemi'], ' dBi at 10 deg', old['g10'], '->', r['g10'])
        g['wb'][b] = w; g['b'][b] = {**old, **r}
        if b == '20m': g['w'] = w
    src = open(os.path.join(HERE, 'gen4.py')).read(); ns = {'np': np}   # redo the near/far split with gen4.py's own rule
    keep = {(d, k, b): r.get('far') for d, v in D.items() for k, g in v['geos'].items() for b, r in g['b'].items() if not r.get('mom')}
    exec(src[src.index('REFSPLIT ='):src.index('# ---------------- geometries')], ns); ns['split_ground'](D)
    for (d, k, b), v in keep.items(): D[d]['geos'][k]['b'][b]['far'] = v   # untouched results keep their figures to the last digit
    json.dump(D, open(F + '.tmp', 'w'), separators=(',', ':')); os.replace(F + '.tmp', F); print(len(R), 'results replaced')
