# Builds the classic-designs library data: for each design and each geometry option,
# NEC-2 (nec2c) antenna-only results per band over average Sommerfeld ground, plus a
# simplified-ground (reflection-coefficient, MMANA-like) run. Feed line, balun and tuner
# are computed in the page so the reader can change them.
import os, sys, json, subprocess, tempfile, itertools, numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NEC = os.environ.get('NEC2C', 'nec2c')
import loop
FT = 0.3048
GND = (13, 0.005)            # average ground
GROUNDS = {'poor': (5, 0.001), 'avg': (13, 0.005), 'good': (20, 0.03), 'salt': (81, 5.0)}
R14 = 0.814e-3               # 14 AWG
R18 = 0.512e-3
BANDF = {'80m': 3.6, '60m': 5.35, '40m': 7.15, '30m': 10.12, '20m': 14.15, '17m': 18.1, '15m': 21.2, '12m': 24.94, '10m': 28.4}

HG = 0.006   # height of 'on the ground' radials (m, 1 mm radius). NEC-2 can't put wires in the soil; 6 mm was calibrated so NEC-2
             # matches N6LF's measured 7.2 MHz on-ground radial data (QEX 2009: 4/8/16/32 radials -> 90/52/41/38 ohm, +2.3/+3.8/+4.2 dB);
             # NEC-2 gives 96/57/44/40 ohm, +2.2/+3.3/+3.7 dB. The old 1 in (25 mm) gave 47/39/37/37 ohm: far too little ground loss.
G = 0.5   # feed / base segment length (m). Must match the neighbouring segments: a 5 cm feed segment next to 0.5 m ones inflated NEC-2 gain by ~1.2 dB
def nseg(a, b, fmax=29.7):
    L = np.linalg.norm(np.subtract(b, a)); return max(1, int(np.ceil(L / (300 / max(fmax, 29.7) / 20))))

def deck(wires, f, ex, ground='somm', loads=(), rp=True, gnd=GND, tl=()):
    D = ['CM x', 'CE']
    for i, (a, b, r, n) in enumerate(wires, 1):
        D.append(f"GW {i} {n} {a[0]:.4f} {a[1]:.4f} {a[2]:.4f} {b[0]:.4f} {b[1]:.4f} {b[2]:.4f} {r}")
    D += ['GE 1', 'LD 5 0 0 0 5.8E7']
    D.append(f"GN 2 0 0 0 {gnd[0]} {gnd[1]}" if ground == 'somm' else f"GN 0 0 0 0 {gnd[0]} {gnd[1]}")
    D += [f"TL {t1} {s1} {t2} {s2} {z0} {ln:.4f} 0 0 0 0" for t1, s1, t2, s2, z0, ln in tl]   # non-radiating transmission lines (hex beam center post)
    D += [f"EX 0 {ex[0]} {ex[1]} 0 1 0", f"FR 0 1 0 0 {f} 0", "RP 0 46 72 1000 0 0 2 5 0 0" if rp else "XQ", "EN"]
    return '\n'.join(D) + '\n'

def run(d):
    with tempfile.TemporaryDirectory() as t:
        open(f"{t}/a.nec", "w").write(d)
        subprocess.run([NEC, "-i", f"{t}/a.nec", "-o", f"{t}/a.out"], check=True, capture_output=True)
        return loop.parse(open(f"{t}/a.out").read())

def W(a, b, r=R14, fmax=29.7, n=None): return (tuple(a), tuple(b), r, n or nseg(a, b, fmax))

def analyse(wires, f, ex, gnd=GND, tl=()):
    full = run(deck(wires, f, ex, gnd=gnd, tl=tl)); simp = run(deck(wires, f, ex, ground='simple', gnd=gnd, tl=tl))
    p, ps = full['pat'], simp['pat']
    hemi = loop.hemi(p); cond = full['Ploss'] / full['Pin']
    phs = np.unique(p[:, 1])
    ph15 = max(phs, key=lambda ph: loop.gat(p, 15, ph))
    def cut(ph):
        ph = ph % 360
        s = p[np.isclose(p[:, 1], ph)]
        if not len(s):  # pattern stored 0..355; ph+180 always on grid
            return []
        return [round(max(g, -30), 1) for t, _, _, _, g in sorted(s.tolist(), key=lambda r: -r[0])]  # elevation 0..90
    g, el, az = loop.best(p); gs, els, _ = loop.best(ps)
    return dict(Z=[round(full['Z'].real, 1), round(full['Z'].imag, 1)],
                g10=round(loop.gmax_el(p, 10), 1), g15=round(loop.gmax_el(p, 15), 1), gmax=round(float(g), 1), to=int(round(el)),
                hemi=round(hemi, 3), hemiS=round(loop.hemi(ps), 3), cond=round(cond, 4),
                mm=[round(loop.gmax_el(ps, 15), 1), round(float(gs), 1), int(round(els)), round(1 - cond, 3)],
                elA=cut(ph15), elB=cut(ph15 + 180),
                elM=[round(max(float(p[np.isclose(p[:, 0], 90 - e), 4].max()), -30), 1) for e in range(0, 92, 2)],   # best over every azimuth at each elevation
                az=[round(max(gg, -30), 1) for t, ph, _, _, gg in p.tolist() if t == 74 and ph % 5 == 0],
                azE={str(e): [round(max(gg, -30), 1) for t, ph, _, _, gg in p.tolist() if t == 90 - e and ph % 5 == 0]
                     for e in sorted({2, 4, 6, 10, 14, 16, 20, 2 * int(round(float(el) / 2))})})

# the reflection-only run is unreliable for radials close to the soil even when it looks consistent: take the split from the raised setups
REFSPLIT = {'vertical': ('base', lambda v: float(v) >= 8), 'rybakov': ('mount', lambda v: v == 'raised'), 'coastal': ('cx', lambda v: v == 'choke')}
def split_ground(out):
    """Split NEC's Sommerfeld ground loss into reflection (far field) and near the antenna.
    far = power the reflection-coefficient (GN 0) run loses = 1 - cond - hemiS. That run is only valid when it is
    physically consistent (hemi <= hemiS <= 1 - cond); wires near the soil break it. There we keep the share of
    launched power lost on reflection, rho = far / (hemi + far), from the closest valid setup of the same design,
    band and ground (it depends on the pattern and soil, not on the radials), and apply it to this setup's hemi."""
    for did, d in out.items():
        names = sorted(o['k'] for o in d['opts']); gi = names.index('gnd') if 'gnd' in names else None
        ents = [(k.split('|'), b, r) for k, g in d['geos'].items() for b, r in g['b'].items()]
        rr = REFSPLIT.get(did); ri = names.index(rr[0]) if rr else None; li = names.index('len') if rr and 'len' in names else None
        def ok(kp, r): return (r['hemi'] - 0.02 <= r['hemiS'] <= 1 - r['cond'] + 0.02 and not r.get('mmBorrowed')
                               and (rr is None or rr[1](kp[ri])))
        for kp, b, r in ents:
            tot = max(0.0, 1 - r['hemi'] - r['cond'])
            if ok(kp, r): far = 1 - r['cond'] - r['hemiS']
            else:
                c = [(sum(a != x for a, x in zip(kp, kq)), kq, rq) for kq, bq, rq in ents
                     if bq == b and ok(kq, rq) and (gi is None or kq[gi] == kp[gi])
                     and (li is None or kq[li] == kp[li])]   # the share depends on the pattern, so on the wire length too
                if not c: r['far'] = None; continue
                def rho_of(rq):
                    fq = max(0.0, 1 - rq['cond'] - rq['hemiS']); return fq / (rq['hemi'] + fq) if rq['hemi'] + fq > 0 else 0
                # radial designs: one share per band and soil (mean of the raised setups) so more radials always means less near loss
                rho = float(np.mean([rho_of(t[2]) for t in c])) if rr else rho_of(min(c, key=lambda t: t[0])[2])
                far = rho * r['hemi'] / (1 - rho) if rho < 1 else tot
            r['far'] = round(min(max(far, 0.0), tot), 3)

# ---------------- geometries ----------------
def doublet(L, apex, shape):
    hc = apex * FT; leg = L / 2 * FT - G / 2   # L is tip to tip, so each leg starts where the feed segment ends
    if shape == 'whip': return whip_doublet(apex)
    if shape == 'flat': he = hc
    else: he = max(6 * FT, hc - leg * np.sin(np.radians(20)))
    dx = np.sqrt(leg ** 2 - (hc - he) ** 2); g = G
    w = [W((-g / 2, 0, hc), (g / 2, 0, hc), R18, n=1), W((-g / 2, 0, hc), (-g / 2 - dx, 0, he), R18), W((g / 2, 0, hc), (g / 2 + dx, 0, he), R18)]
    return w, (1, 1), dict(ends=round(he / FT))

RWD = 1e-3   # one radius for whip and drop wire (house rule for NEC-2)
WVEE = 14.0   # degrees from hub to whip tip, estimated from K5OHY's photo (tips about 4 ft above the hub)
def whip_doublet(apex, r=RWD, vee=WVEE):
    # K5OHY's portable 44 ft doublet: two 17 ft whips in a shallow V, 5 ft of wire clipped to each tip and hanging straight down.
    # Each whip leaves the hub at about twice the V angle and bends over until its tip is nearly level: four straight pieces on an arc
    hc = apex * FT; g = G / 2; N = 4; pts = [(g, hc)]; wl = 17 * FT - g   # the feed segment is the first part of each whip
    for i in range(N):
        t = np.radians(2 * vee * (1 - (i + 0.5) / N)); x, z = pts[-1]; pts.append((x + wl / N * np.cos(t), z + wl / N * np.sin(t)))
    pts.append((pts[-1][0], pts[-1][1] - 5 * FT))
    w = [W((-g, 0, hc), (g, 0, hc), r, n=1)]
    for sg in (-1, 1): w += [W((sg * a[0], 0, a[1]), (sg * b[0], 0, b[1]), r) for a, b in zip(pts, pts[1:])]
    return w, (1, 1), dict(ends=round(pts[-1][1] / FT), tips=round(pts[-2][1] / FT))

def dipole20(h, shape, leg=None):
    hc = h * FT; leg = leg or 5.05; g = G
    he = hc if shape == 'flat' else hc - leg * np.sin(np.radians(30))
    dx = np.sqrt(leg ** 2 - (hc - he) ** 2)
    w = [W((-g / 2, 0, hc), (g / 2, 0, hc), n=1), W((-g / 2, 0, hc), (-g / 2 - dx, 0, he), fmax=14.5 * 2), W((g / 2, 0, hc), (g / 2 + dx, 0, he), fmax=29)]
    return w, (1, 1), dict(ends=round(he / FT, 1), leg=leg)

def trim(build, f, lo, hi, *args):
    # leg length for X=0 at f (secant on two NEC runs)
    def X(L):
        w, ex, _ = build(*args, leg=L); return run(deck(w, f, ex, rp=False))['Z'].imag
    a, b = lo, hi; xa, xb = X(a), X(b)
    for _ in range(6):
        c = b - xb * (b - a) / (xb - xa); a, xa, b, xb = b, xb, c, X(c)
        if abs(xb) < 2: break
    return b

def efhw(top, shape, Lft=66):
    L = Lft * FT; feed = 3 * FT; hc = top * FT
    if shape == 'sloper':
        dx = np.sqrt(L ** 2 - (hc - feed) ** 2); path = [(0, 0, feed), (dx, 0, hc)]
    elif shape == 'invv':
        half = L / 2; far = max(10 * FT, hc - 28 * FT); feed = max(feed, hc - 28 * FT)
        d1 = np.sqrt(half ** 2 - (hc - feed) ** 2); d2 = np.sqrt(half ** 2 - (hc - far) ** 2); path = [(0, 0, feed), (d1, 0, hc), (d1 + d2, 0, far)]
    else:  # inverted L: up 'top' then horizontal
        path = [(0, 0, feed), (0, 0, hc), (L - (hc - feed), 0, hc)]
    w = [W((-G, 0, feed), (0, 0, feed), R18, n=1)]
    for a, b in zip(path, path[1:]): w.append(W(a, b, R18))
    w.append(W((-G, 0, feed), (-G - 10 * FT, 0, 0.5 * FT), R18))   # 10 ft counterpoise / coax shield stub
    return w, (1, 1), dict(wire=Lft)

def efhw_trim(top, shape, base=66):
    # cut the wire the way builders do: the length that keeps the worst SWR (ideal 49:1, 50 ohm) lowest on 40/20/15/10 m (and 80 m for the 132 ft wire)
    best = None
    for Lft in (np.arange(64, 72.01, 0.5) if base == 66 else np.arange(126, 142.01, 0.5)):
        w, ex, _ = efhw(top, shape, Lft); worst = 0
        for f in ((7.15, 14.15, 21.2, 28.4) if base == 66 else (3.6, 7.15, 14.15, 21.2, 28.4)):
            z = run(deck(w, f, ex, rp=False))['Z'] / 49; g = abs((z - 50) / (z + 50)); worst = max(worst, (1 + g) / (1 - g))
        if best is None or worst < best[0]: best = (worst, Lft)
    return efhw(top, shape, float(best[1]))

def efhwv(fh, Lft, cp=3):
    # vertical end-fed half-wave for 20-10 m: wire straight up a pole from the feed point, 10 ft counterpoise / coax stub sloping away
    L = Lft * FT; feed = fh * FT
    w = [W((-G, 0, feed), (0, 0, feed), R18, n=1), W((0, 0, feed), (0, 0, feed + L), R18),
         W((-G, 0, feed), (-G - np.sqrt(max((cp * FT) ** 2 - max(feed - 0.15, 0) ** 2, 0.01)), 0, min(feed, 0.15)), R18)]
    return w, (1, 1), dict(wire=Lft)

def efhwv_trim(fh):
    best = None
    # a 20 m half-wave is a half-wave multiple on 10 m only (15 m is 3/4 wave), so cut it for 20 and 10 m
    for Lft in np.arange(31, 35.01, 0.125):
        w, ex, _ = efhwv(fh, Lft); worst = 0
        for f in (14.15, 28.4):
            z = run(deck(w, f, ex, rp=False))['Z'] / 49; g = abs((z - 50) / (z + 50)); worst = max(worst, (1 + g) / (1 - g))
        if best is None or worst < best[0]: best = (worst, Lft)
    w, ex, info = efhwv(fh, float(best[1])); info['worst'] = round(best[0], 2); return w, ex, info

EVTRIM = {}
def efhwv_band(o, band):
    # wire 'res': a half-wave cut for this band (lowest SWR through an ideal 49:1); 'w20': the 20 m wire (cut for 20 and 10 m) on every band
    if o['wire'] == 'w20': return efhwv_trim(o['fh'])
    k_ = (o['fh'], band)
    if k_ not in EVTRIM:
        f = BANDF[band]; half = 299.79 / f / 2 / FT; best = None
        for Lft in np.arange(half * 0.88, half * 1.0, 0.125):
            w, ex, _ = efhwv(o['fh'], Lft); z = run(deck(w, f, ex, rp=False))['Z'] / 49; g = abs((z - 50) / (z + 50)); swr = (1 + g) / (1 - g)
            if best is None or swr < best[0]: best = (swr, Lft)
        EVTRIM[k_] = float(best[1])
    return efhwv(o['fh'], EVTRIM[k_])

VTRIM = {}
def vbuild(base, nrad, f, leg=None):
    # quarter-wave for the band; raised radials slope from the base to stakes 6 in up (portable style);
    # base 0 = ground mounted, radials 1 in up (NEC-2 can't bury wires)
    lam = 299.79 / f; zb = base * FT if base else HG; L = leg or 0.24 * lam; rad = 0.25 * lam; r = 1e-3
    tip = 0.15 if base else zb; dz = zb - tip; rh = np.sqrt(max(rad ** 2 - dz ** 2, 0.01)); fm = f * 1.1
    w = [W((0, 0, zb), (0, 0, zb + G), r, n=1), W((0, 0, zb + G), (0, 0, zb + G + L), r, fmax=fm)]
    for k in range(nrad):
        a = 2 * np.pi * k / nrad; w.append(W((0, 0, zb), (rh * np.cos(a), rh * np.sin(a), tip), R18 if base else 1e-3, fmax=fm))
    return w, (1, 1), {}
def vtrim(base, nrad, f):
    k = (base, nrad, f)
    if k not in VTRIM:
        lam = 299.79 / f
        def X(L): w, ex, _ = vbuild(base, nrad, f, leg=L); return run(deck(w, f, ex, rp=False))['Z'].imag
        a, b = 0.22 * lam, 0.25 * lam; xa, xb = X(a), X(b)
        for _ in range(8):
            c = b - xb * (b - a) / (xb - xa); a, xa, b, xb = b, xb, c, X(c)
            if abs(xb) < 1: break
        VTRIM[k] = b
    return VTRIM[k]
def vertical_band(o, band):
    f = BANDF[band]; return vbuild(o['base'], o['nrad'], f, leg=vtrim(o['base'], o['nrad'], f))

def loop40(h, size=140, shape='square', feed='side'):
    # flat loop, 'size' ft of wire, fed at the middle of one side; square on 4 supports or equilateral triangle on 3
    z = h * FT; n = 4 if shape == 'square' else 3; s = size / n * FT
    if n == 4: c = [(0, 0, z), (s, 0, z), (s, s, z), (0, s, z)]
    else: c = [(0, 0, z), (s, 0, z), (s / 2, s * np.sqrt(3) / 2, z)]
    if feed == 'corner':   # feed segment starts right at a corner (where most people put the feed, at a support)
        P = [np.array(p, float) for p in c]; u = (P[1] - P[0]) / np.linalg.norm(P[1] - P[0]); p1 = P[0] + u * G
        w = [W(tuple(P[0]), tuple(p1), n=1), W(tuple(p1), c[1])] + [W(c[i], c[(i + 1) % n]) for i in range(1, n)]
        return w, (1, 1), {}
    w = [W((s / 2 - G / 2, 0, z), (s / 2 + G / 2, 0, z), n=1), W((s / 2 + G / 2, 0, z), c[1])]
    w += [W(c[i], c[(i + 1) % n]) for i in range(1, n)]
    w.append(W(c[0], (s / 2 - G / 2, 0, z)))
    return w, (1, 1), {}

def halfsquare(top, k=1.0, f=14.15):
    zt = top * FT; v = 17 * FT * k * 14.15 / f; span = 34.4 * FT * k * 14.15 / f
    w = [W((0, 0, zt - v), (0, 0, zt - G)), W((0, 0, zt - G), (0, 0, zt), n=1), W((0, 0, zt), (span, 0, zt)), W((span, 0, zt), (span, 0, zt - v))]
    return w, (2, 1), dict(k=round(k, 4))

def halfsquare_trim(top, f=14.15):
    # scale both verticals and the top wire together until the corner feed is resonant on this band
    def X(k): w, ex, _ = halfsquare(top, k, f); return run(deck(w, f, ex, rp=False))['Z'].imag
    a, b = 1.0, 1.05; xa, xb = X(a), X(b)
    for _ in range(8):
        c = b - xb * (b - a) / (xb - xa); a, xa, b, xb = b, xb, c, X(c)
        if abs(xb) < 1: break
    return halfsquare(top, b, f)
def halfsquare_band(o, band):
    f = BANDF[band]
    if o['top'] * FT - 17 * FT * 1.04 * 14.15 / f < 1 * FT: return None   # verticals would reach the ground: not on this band at this height
    return halfsquare_trim(o['top'], f)


# ---------------- added designs (Dec 17) ----------------
def loop_fed(pts, edge, frac, gap=G, r=R14, fmax=29.7):
    """closed polygon pts; fed wire of length gap centred at fraction frac of edge (pts[edge] -> pts[edge+1])."""
    n = len(pts); P = [np.array(p, float) for p in pts]
    a, b = P[edge], P[(edge + 1) % n]; u = (b - a) / np.linalg.norm(b - a); c = a + (b - a) * frac
    p0, p1 = c - u * gap / 2, c + u * gap / 2
    chain = [p1] + [P[(edge + 1 + i) % n] for i in range(n)] + [p0]
    w = [W(tuple(p0), tuple(p1), r, n=1)]
    for q0, q1 in zip(chain, chain[1:]): w.append(W(tuple(q0), tuple(q1), r, fmax=fmax))
    return w

def delta_geom(bottom, feed, k=1.0, f=14.15):
    lam = 299.79 / f; side = lam / 3 * k; zb = bottom * FT; h = side * np.sqrt(3) / 2
    pts = [(-side / 2, 0, zb), (0, 0, zb + h), (side / 2, 0, zb)]   # left corner, apex, right corner
    edge, frac = {'bottom': (2, 0.5), 'corner': (0, (G / 2 + 0.02) / side), 'apex': (0, 0.25)}[feed]
    # 'apex': a quarter wave down from the apex = 3/4 of a side (perimeter ~1 wavelength), so 1/4 of the side up from the corner
    return loop_fed(pts, edge, frac, fmax=15.5), (1, 1), dict(k=round(k, 4))
def delta_trim(bottom, feed, gnd=GND, f=14.15):
    def X(k): w, ex, _ = delta_geom(bottom, feed, k, f); return run(deck(w, f, ex, rp=False, gnd=gnd))['Z'].imag
    a, b = 1.0, 1.04; xa, xb = X(a), X(b)
    for _ in range(8):
        c = b - xb * (b - a) / (xb - xa); a, xa, b, xb = b, xb, c, X(c)
        if abs(xb) < 1: break
    return delta_geom(bottom, feed, b, f)

LTRIM = {}
def linked_band(o, band):
    f = BANDF[band]; key_ = (o['apex'], o['shape'], band)
    def build(leg):
        hc = o['apex'] * FT; g = G
        he = hc if o['shape'] == 'flat' else max(min(hc, 1.8), hc - leg * np.sin(np.radians(30)))
        dx = np.sqrt(leg ** 2 - (hc - he) ** 2)
        return [W((-g / 2, 0, hc), (g / 2, 0, hc), n=1), W((-g / 2, 0, hc), (-g / 2 - dx, 0, he), fmax=f * 1.1), W((g / 2, 0, hc), (g / 2 + dx, 0, he), fmax=f * 1.1)]
    if key_ not in LTRIM:
        lam = 299.79 / f
        def X(L): return run(deck(build(L), f, (1, 1), rp=False))['Z'].imag
        a, b = 0.23 * lam, 0.25 * lam; xa, xb = X(a), X(b)
        for _ in range(8):
            c = b - xb * (b - a) / (xb - xa); a, xa, b, xb = b, xb, c, X(c)
            if abs(xb) < 1: break
        LTRIM[key_] = b
    return build(LTRIM[key_]), (1, 1), {}

def efrw(L, shape, top):
    Lm = L * FT; feed = 3 * FT; hc = top * FT
    if shape == 'sloper':
        dz = min(hc - feed, Lm * 0.8); dx = np.sqrt(Lm ** 2 - dz ** 2); path = [(0, 0, feed), (dx, 0, feed + dz)]
    else:
        up = min(hc - feed, Lm); path = [(0, 0, feed), (0, 0, feed + up)] + ([(Lm - up, 0, feed + up)] if Lm - up > 0.1 else [])
    w = [W((-G, 0, feed), (0, 0, feed), R18, n=1)]
    for a, b in zip(path, path[1:]): w.append(W(a, b, R18))
    w.append(W((-G, 0, feed), (-G - 17 * FT * 0.95, 0, 0.3), R18))   # 17 ft counterpoise sloping to the ground
    return w, (1, 1), dict(wire=L)

def ryb_band(o, band):
    # Random-wire vertical (the classic Rybakov is 25 ft) through a 4:1 or 9:1 unun. 'raised': feed 3.5 ft up, radials run out nearly level (fence posts).
    # 'ground': unun at the foot of the pole (1 ft up), radials drop to the soil and lie on it (modeled 1 in up:
    # NEC-2 can't bury wires, so 1-2 ground radials come out somewhat optimistic).
    whip = o['len'] * FT; rad = 16.6 * FT; r = 1e-3; n = o['nrad']
    zb = 3.5 * FT if o['mount'] == 'raised' else 1 * FT
    w = [W((0, 0, zb), (0, 0, zb + G), r, n=1), W((0, 0, zb + G), (0, 0, zb + whip), r)]
    for k in range(n):
        a = 2 * np.pi * k / n; c, s_ = np.cos(a), np.sin(a)
        if o['mount'] == 'raised':
            w.append(W((0, 0, zb), (rad * c, rad * s_, zb * 0.9), r))
        else:
            d = 0.35; w.append(W((0, 0, zb), (d * c, d * s_, HG), r)); w.append(W((d * c, d * s_, HG), ((rad - 0.4) * c, (rad - 0.4) * s_, HG), r))
    return w, (1, 1), {}

R16 = 0.645e-3               # 16 AWG
def coastal_band(o, band, k=2):
    # Coastal 20 (Walt K4OGO): 17.5 ft of wire straight up from the feed point and one short radial.
    # 3 ft lower wire hangs straight down in line with the top one. 11 ft (VA3QV's counterpoise) and 17 ft (about a quarter-wave on 20 m) slope out to just above the ground.
    # The lower wire is so short that half a segment matters: the feed segment is centered on the split, and every segment is about that long.
    up = 17.5 * FT; lo = o['low'] * FT; zf = o['fh'] * FT; g = 2 * 3 * FT / (2 * k + 1); n = lambda L: max(1, int(round(L / g)))
    a, b = (0, 0, zf - g / 2), (0, 0, zf + g / 2); ll = lo - g / 2; drop = ll if o['low'] == 3 else a[2] - 0.05
    w = [W(a, b, R16, n=1), W(b, (0, 0, zf + up), R16, n=n(up - g / 2)),
         W(a, (np.sqrt(max(ll ** 2 - drop ** 2, 0)), 0, a[2] - drop), R16, n=n(ll))]
    if o['cx'] != 'choke':   # no choke at the feed point: the outside of the coax shield is a second lower wire. It drops to the soil and lies on it
        # (modeled like our on-ground radials, 1 mm radius 6 mm up) as far as the radio, where a choke ends it
        L = float(o['cx']) * FT; dx = 0.6; d = np.hypot(dx, a[2] - HG)
        w += [W(a, (-dx, 0, HG), 1e-3, n=n(d)), W((-dx, 0, HG), (-dx - (L - d), 0, HG), 1e-3, n=n(L - d))]
    return w, (1, 1), {}

CTRIM = {}
def chal_build(f, Lw, base):
    zb = base * FT; cp = Lw * 0.35; fm = f * 1.1
    w = [W((0, 0, zb), (0, 0, zb + G), 1e-3, n=1), W((0, 0, zb + G), (0, 0, zb + G + Lw), 1e-3, fmax=fm),
         W((0, 0, zb), (np.sqrt(max(cp ** 2 - (zb - 0.05) ** 2, 0.01)), 0, 0.05), R18, fmax=fm)]   # counterpoise laid out to the ground
    return w
def chal_band(o, band):
    f = BANDF[band]; k = (o['base'], band)
    if k not in CTRIM:
        lam = 299.79 / f
        def X(L): return run(deck(chal_build(f, L, o['base']), f, (1, 1), rp=False))['Z'].imag
        a, b = 0.33 * lam, 0.37 * lam; xa, xb = X(a), X(b)
        for _ in range(8):
            c = b - xb * (b - a) / (xb - xa); a, xa, b, xb = b, xb, c, X(c)
            if abs(xb) < 2: break
        CTRIM[k] = b
    return chal_build(f, CTRIM[k], o['base']), (1, 1), {}

ATRIM = {}
def el_build(f, L, x, zb, feed):
    rad = 0.25 * 299.79 / f; fm = f * 1.15; tip = 0.6
    dz = zb - tip; rh = np.sqrt(max(rad ** 2 - dz ** 2, 0.01))
    w = [W((x, 0, zb), (x, 0, zb + G), 1e-3, n=1) if feed else W((x, 0, zb), (x, 0, zb + G), 1e-3, n=1),
         W((x, 0, zb + G), (x, 0, zb + G + L), 1e-3, fmax=fm)]
    for sgn in (1, -1): w.append(W((x, 0, zb), (x, sgn * rh, tip), R18, fmax=fm))   # two radials, broadside to the boom
    return w
def el_trim(f_target, zb):
    k = (round(f_target, 3), zb)
    if k not in ATRIM:
        lam = 299.79 / f_target
        def X(L): return run(deck(el_build(f_target, L, 0, zb, True), f_target, (1, 1), rp=False))['Z'].imag
        a, b = 0.22 * lam, 0.25 * lam; xa, xb = X(a), X(b)
        for _ in range(8):
            c = b - xb * (b - a) / (xb - xa); a, xa, b, xb = b, xb, c, X(c)
            if abs(xb) < 1: break
        ATRIM[k] = b
    return ATRIM[k]
def array_band(o, band):
    f = BANDF[band]; zb = 4 * FT; lam = 299.79 / f; sp = o['sp'] * lam
    els = [('refl', -sp, f * 0.982), ('drv', 0.0, f * 1.018)] + ([('dir', sp, f * 1.05)] if o['nel'] == 3 else [])
    w = []
    for name, x, ft in els:
        L = el_trim(ft, zb); w += el_build(f, L, x, zb, name == 'drv')
    return w, (5, 1), {}          # wire 5 = driven element's feed segment (4 wires per element, reflector first)

MTRIM = {}
IN = 0.0254
# KJ6ER Marauder field dimensions (inches) from his Dec 2026 PDF: driven whip, reflector whip, crosswire (top and bottom identical)
KJM = {'20m': (189, 227, 152), '17m': (145, 176, 118), '15m': (122, 149, 100), '12m': (101, 125, 84), '10m': (89, 112, 75)}
def mar_build(band, k=1.0, gap=6, zb_in=20, pig=8, rr=2e-3):  # one radius for every wire: stepped radii (thick whip, thin wire) broke NEC-2's power balance by 13%
    # 20 in PVC bases, 8 in pigtail from the unun to the driven whip, top crosswire from the driven whip tip to a 6 in nylon
    # gap at the (taller) reflector tip, bottom crosswire from the reflector base back to a 6 in gap at the driven base,
    # 48 in counterpoise drooping to the ground. k scales all his field lengths: he notes the model wants them ~4% longer.
    rw, fw, cw = [x * k for x in KJM[band]]; zb = zb_in * IN; Hd = zb + (pig + rw) * IN; Hr = zb + fw * IN
    L = (cw + gap) * IN; S = np.sqrt(L ** 2 - (Hr - Hd) ** 2); u = np.array([S, 0, Hr - Hd]) / L
    tip = np.array([0, 0, Hd]) + u * cw * IN
    return [W((0, 0, zb), (0, 0, zb + G), rr, n=1), W((0, 0, zb + G), (0, 0, Hd), rr), W((0, 0, Hd), tuple(tip), rr),
            W((S, 0, Hr), (S, 0, zb), rr), W((S, 0, zb), (gap * IN, 0, zb), rr), W((0, 0, zb), (-1.0, 0, 0.05), rr)]
def marauder_band(o, band):
    f = BANDF[band]
    if band not in MTRIM:
        ks = np.arange(1.0, 1.26, 0.01); Z = [run(deck(mar_build(band, k), f, (1, 1), rp=False))['Z'] for k in ks]
        best = None
        for i in range(len(ks) - 1):
            if Z[i].imag * Z[i + 1].imag <= 0 and Z[i].real > 800:
                k = ks[i] + 0.01 * Z[i].imag / (Z[i].imag - Z[i + 1].imag)
                if best is None or Z[i].real > best[1]: best = (k, Z[i].real)
        MTRIM[band] = best[0] if best else ks[int(np.argmax([z.real for z in Z]))]
    return mar_build(band, MTRIM[band]), (1, 1), dict(k=round(MTRIM[band], 3))

ALLB = ['80m', '60m', '40m', '30m', '20m', '17m', '15m', '12m', '10m']

def dipole_band(o, band):
    # resonant half-wave for this band, center height in feet (the page shows it in wavelengths too)
    return linked_band(dict(apex=o['h'], shape=o['shape']), band)


EDZL = {'edz': 1.25, 'half2': 0.96}   # total length in wavelengths: extended double Zepp (two 5/8 waves), or two half-waves in phase (0.48 each, bare wire)
def edz_band(o, band):
    # straight level wire cut for one band, fed in the middle
    f = BANDF[band]; x = EDZL[o['len']] * 299.79 / f / 2; z = o['h'] * FT; g = G / 2
    return [W((-g, 0, z), (g, 0, z), n=1), W((-g, 0, z), (-x, 0, z)), W((g, 0, z), (x, 0, z))], (1, 1), {}

# Lazy-H family: two level wires one above the other, fed in phase through two equal lengths of balanced line from a junction halfway between.
# 'exp' is L.B. Cebik's 44 ft wires 22 ft apart, used on every band; 'lazy' (1 wave long) and 'stack' (half-wave dipoles) are cut for the band, half a wave apart.
PHL = {600: (600, 0.95, 0.118), 450: (400, 0.91, 0.175)}   # Z0, velocity factor, loss k1 (dB/100 m at 1 MHz, times sqrt f): same figures as LINES in index.html
def lazy_dims(ver, f):   # wire length and spacing, m
    lam = 299.79 / f
    return (44 * FT, 22 * FT) if ver == 'exp' else (0.96 * lam, 0.5 * lam) if ver == 'lazy' else (0.482 * lam, 0.5 * lam)
def lazy_wires(L, z1, z2):
    g = G / 2; w = []
    for z in (z1, z2): w += [W((-L / 2, 0, z), (-g, 0, z)), W((-g, 0, z), (g, 0, z), n=1), W((g, 0, z), (L / 2, 0, z))]
    return w   # wires 2 and 5 are the two feed segments
def lazy_net(w, f, half, pl, gnd=GND):
    """Junction impedance and phasing-line efficiency with real (lossy) line, from the two wires' NEC admittance matrix."""
    z0, vf, k1 = PHL[pl]; g = complex(k1 * np.sqrt(f) * half / 100 / 8.686, 2 * np.pi * f / 299.79 * half / vf); at = {t: 1 + sum(x[3] for x in w[:t - 1]) for t in (2, 5)}
    def I(r, seg): c = [c for c in r['cur'] if int(c[0]) == seg][0]; return complex(c[6], c[7])
    Y = np.array([[I(r, at[2]), I(r, at[5])] for r in (run(deck(w, f, (t, 1), rp=False, gnd=gnd)) for t in (2, 5))]).T; Y = (Y + Y.T) / 2
    s, m = 1 / (z0 * np.tanh(g)), -1 / (z0 * np.sinh(g))
    V = np.linalg.solve(Y + s * np.eye(2), -m * np.ones(2)); Iin = 2 * s + m * V.sum()   # 1 V at the junction
    return 1 / Iin, float((V * np.conj(Y @ V)).real.sum() / Iin.real)
def lazy_band(o, band):
    f = BANDF[band]; L, sp = lazy_dims(o['ver'], f); zt = o['h'] * FT; zb = zt - sp
    if zb < 7.9 * FT: return None   # lower wire would hang within reach
    w = lazy_wires(L, zb, zt); z0, vf, _ = PHL[o['pl']]; e = sp / 2 / vf; z, eff = lazy_net(w, f, sp / 2, o['pl']); zm = (zb + zt) / 2
    w.append(W((-0.01, 0, zm), (0.01, 0, zm), 5e-4, n=1))   # tiny feed segment at the junction; the phasing lines are NEC line cards
    return w, (7, 1), dict(tl=[[7, 1, 2, 1, z0, e], [7, 1, 5, 1, z0, e]], Z=z, eff=eff)

def vdip_wires(bottom, Lm, fmax):
    # vertical center-fed wire: bottom end at `bottom` ft, total length Lm metres, feed segment G in the middle
    zb = bottom * FT; zc = zb + Lm / 2; g = G
    return [W((0, 0, zc - g / 2), (0, 0, zc + g / 2), R14, n=1), W((0, 0, zc - g / 2), (0, 0, zb), R14, fmax=fmax), W((0, 0, zc + g / 2), (0, 0, zb + Lm), R14, fmax=fmax)]
VDTRIM = {}
def vdipole_band(o, band):
    # resonant vertical half-wave dipole, trimmed to X = 0 on each band over the chosen soil, coax leaves at right angles
    f = BANDF[band]; gp = GROUNDS[o['gnd']]; k_ = (o['bottom'], o['gnd'], band)
    if k_ not in VDTRIM:
        lam = 299.79 / f
        def X(L): return run(deck(vdip_wires(o['bottom'], L, f * 1.1), f, (1, 1), rp=False, gnd=gp))['Z'].imag
        a, b = 0.46 * lam, 0.5 * lam; xa, xb = X(a), X(b)
        for _ in range(8):
            c = b - xb * (b - a) / (xb - xa); a, xa, b, xb = b, xb, c, X(c)
            if abs(xb) < 1: break
        VDTRIM[k_] = b
    return vdip_wires(o['bottom'], VDTRIM[k_], f * 1.1), (1, 1), {}
def vdoublet(bottom, Lft):
    # L.B. Cebik's 30-10 m vertical doublet: a 20 m-size wire (about 33 ft) hung vertically, fed in the middle with parallel line to a tuner
    return vdip_wires(bottom, Lft * FT, 29.7), (1, 1), dict(wire=Lft)
def moxon_dims(f, r=R14):
    # L.B. Cebik's Moxon rectangle equations (regression on NEC models, "Designing Moxon Rectangles by Equation and by Model"):
    # A = width, B = driven tail, C = gap between tails, D = reflector tail, in wavelengths, from d1 = log10(wire diameter in wavelengths)
    lam = 299.79 / f; d1 = np.log10(2 * r / lam)
    A = (-0.0008571428571 * d1 ** 2 - 0.009571428571 * d1 + 0.3398571429) * lam
    B = (-0.002142857143 * d1 ** 2 - 0.02035714286 * d1 + 0.008285714286) * lam
    C = (0.001809523381 * d1 ** 2 + 0.01780952381 * d1 + 0.05164285714) * lam
    D = (0.001 * d1 + 0.07178571429) * lam
    return A, B, C, D
def moxon_band(o, band):
    # horizontal wire Moxon for one band, 14 AWG, fed in the middle of the driven element with 50 ohm coax; beam fires toward +x
    f = BANDF[band]; A, B, C, D = moxon_dims(f); E = B + C + D; z = o['h'] * FT; a = A / 2
    w = [W((0, -G / 2, z), (0, G / 2, z), n=1), W((0, G / 2, z), (0, a, z)), W((0, -G / 2, z), (0, -a, z)), W((0, a, z), (-B, a, z)), W((0, -a, z), (-B, -a, z)),
         W((-E, -a, z), (-E, a, z)), W((-E, a, z), (-E + D, a, z)), W((-E, -a, z), (-E + D, -a, z))]
    return w, (1, 1), dict(dims_ft=[round(x / FT, 2) for x in (A, B, C, D)])
RWHIP = 4e-3   # telescoping whip, one average radius (stepped radii upset NEC-2's power balance)
VEE = np.radians(35)   # SaVVy-style V: each whip rises about 35 deg from the hub (K5OHY's SaVVy model: 17 ft whips, tips 2.98 m above the hub)
def wy_el(x, L, z, feed, vee=False):
    a = L / 2; c, sn = (np.cos(VEE), np.sin(VEE)) if vee else (1.0, 0.0)
    if feed:
        g = G / 2; r = a - g
        return [W((x, -g, z), (x, g, z), RWHIP, n=1), W((x, g, z), (x, g + r * c, z + r * sn), RWHIP), W((x, -g, z), (x, -g - r * c, z + r * sn), RWHIP)]
    if vee:
        n = nseg((0, 0, 0), (0, a, 0))
        return [W((x, -a * c, z + a * sn), (x, 0, z), RWHIP, n=n), W((x, 0, z), (x, a * c, z + a * sn), RWHIP, n=n)]
    return [W((x, -a, z), (x, a, z), RWHIP, n=2 * nseg((0, 0, 0), (0, a, 0)) + 1)]
def boom_ft(band, boom, nel):   # 'ideal' = 0.15 wavelength for 2 elements, 0.3 for 3 (full-size Yagi practice)
    return (0.15 if nel == 2 else 0.3) * 299.79 / BANDF[band] / FT if boom == 'ideal' else boom
def wy_build(f, h, boom, nel, Ld, kr, kd, vee=False):
    z = h * FT; bm = boom * FT
    if nel == 2: return wy_el(0, Ld, z, True, vee) + wy_el(-bm if kr > 1 else bm, Ld * kr, z, False, vee)   # kr > 1: reflector behind; kr < 1: director in front (the SaVVy way)
    return wy_el(0, Ld, z, True, vee) + wy_el(-bm / 2, Ld * kr, z, False, vee) + wy_el(bm / 2, Ld * kd, z, False, vee)
WYT = {}
def wy_tune(band, boom, nel, vee=False):
    # tuned once at 30 ft per band, boom, element count and shape (a builder sets the lengths once):
    # parasitic lengths kr/kd times the driven length, driven trimmed to X = 0; 2 elements try a reflector or a director
    k_ = (band, boom, nel, vee)
    if k_ in WYT: return WYT[k_]
    f = BANDF[band]; lam = 299.79 / f; best = None; bm = boom_ft(band, boom, nel)
    def Z(Ld, kr, kd): return run(deck(wy_build(f, 30, bm, nel, Ld, kr, kd, vee), f, (1, 1), rp=False))['Z']
    for kr in ([1.03, 1.05, 1.07, 1.09] + ([0.94, 0.96, 0.98] if nel == 2 else [])):
        for kd in ([0.94] if nel == 2 else [0.9, 0.93, 0.96]):
            a, b = 0.44 * lam * (1.08 if vee else 1), 0.5 * lam * (1.08 if vee else 1); xa, xb = Z(a, kr, kd).imag, Z(b, kr, kd).imag
            for _ in range(10):
                c = b - xb * (b - a) / (xb - xa); a, xa, b = b, xb, c; xb = Z(b, kr, kd).imag
                if abs(xb) < 1: break
            r = analyse(wy_build(f, 30, bm, nel, b, kr, kd, vee), f, (1, 1)); az = r['az']; sc = r['gmax'] + 0.1 * (max(az) - min(az[30:43])) - 0.1 * max(0, 25 - r['Z'][0])   # gain, F/B, and a feed point of at least 25 ohm (easy to match)
            if best is None or sc > best[0]: best = (sc, b, kr, kd)
    WYT[k_] = best[1:]; return WYT[k_]
def wyagi_band(o, band):
    vee = o['shape'] == 'vee'; Ld, kr, kd = wy_tune(band, o['boom'], o['nel'], vee)
    return wy_build(BANDF[band], o['h'], boom_ft(band, o['boom'], o['nel']), o['nel'], Ld, kr, kd, vee), (1, 1), {}
# JN1GLB's 6-band broadband hex beam (BBHEX), from the MMANA file K5OHY has: 9 wires per band (driver: 2 from the post to the
# corners, 2 corner-to-tip; reflector: back wire, 2 sides, 2 tails to the support tips), bands stacked 0.85/0.55/0.35/0.2/0.08 m
# down the center post. 6 m left out. NEC-2 can't take MMANA's 1 mm twin-wire post (power balance off by 40 percent), so each driver
# gets a 0.2 m center segment and the post is NEC transmission lines (TL cards, 100 ohm) between them; driver tips are then
# trimmed once in NEC-2 so each band is resonant (all wires 1 mm diameter as in the file).
HEXRAW = [[2.786, -1.609, 0.85, 0.03, -0.0005, 0.85], [2.786, 1.609, 0.85, 0.03, 0.0005, 0.85], [0.7124, -2.806, 0.85, 2.786, -1.609, 0.85], [0.7124, 2.806, 0.85, 2.786, 1.609, 0.85], [-2.786, -1.609, 0.85, -2.786, 1.609, 0.85], [-2.786, -1.609, 0.85, 0.0, -3.217, 0.85], [-2.786, 1.609, 0.85, 0.0, 3.217, 0.85], [0.0, -3.217, 0.85, 0.3775, -2.999, 0.85], [0.0, 3.217, 0.85, 0.3775, 2.999, 0.85], [2.19, -1.264, 0.55, 0.03, -0.0005, 0.55], [2.19, 1.264, 0.55, 0.03, 0.0005, 0.55], [0.634, -2.163, 0.55, 2.19, -1.264, 0.55], [0.634, 2.163, 0.55, 2.19, 1.264, 0.55], [-2.19, -1.264, 0.55, -2.19, 1.264, 0.55], [-2.19, -1.264, 0.55, 0.0, -2.529, 0.55], [-2.19, 1.264, 0.55, 0.0, 2.529, 0.55], [0.0, -2.529, 0.55, 0.249, -2.385, 0.55], [0.0, 2.529, 0.55, 0.249, 2.385, 0.55], [1.891, -1.092, 0.35, 0.03, -0.0005, 0.35], [1.891, 1.092, 0.35, 0.03, 0.0005, 0.35], [0.558, -1.862, 0.35, 1.891, -1.092, 0.35], [0.558, 1.862, 0.35, 1.891, 1.092, 0.35], [-1.891, -1.092, 0.35, -1.891, 1.092, 0.35], [-1.891, -1.092, 0.35, 0.0, -2.184, 0.35], [-1.891, 1.092, 0.35, 0.0, 2.184, 0.35], [0.0, -2.184, 0.35, 0.207, -2.064, 0.35], [0.0, 2.184, 0.35, 0.207, 2.064, 0.35], [1.598, -0.923, 0.2, 0.03, -0.0005, 0.2], [1.598, 0.923, 0.2, 0.03, 0.0005, 0.2], [0.477, -1.57, 0.2, 1.598, -0.923, 0.2], [0.477, 1.57, 0.2, 1.598, 0.923, 0.2], [-1.598, -0.923, 0.2, -1.598, 0.923, 0.2], [-1.598, -0.923, 0.2, 0.0, -1.845, 0.2], [-1.598, 0.923, 0.2, 0.0, 1.845, 0.2], [0.0, -1.845, 0.2, 0.177, -1.743, 0.2], [0.0, 1.845, 0.2, 0.177, 1.743, 0.2], [1.409, -0.813, 0.08, 0.03, -0.0005, 0.08], [1.409, 0.813, 0.08, 0.03, 0.0005, 0.08], [0.431, -1.377, 0.08, 1.409, -0.813, 0.08], [0.431, 1.377, 0.08, 1.409, 0.813, 0.08], [-1.409, -0.813, 0.08, -1.409, 0.813, 0.08], [-1.409, -0.813, 0.08, 0.0, -1.626, 0.08], [-1.409, 0.813, 0.08, 0.0, 1.626, 0.08], [0.0, -1.626, 0.08, 0.171, -1.528, 0.08], [0.0, 1.626, 0.08, 0.171, 1.528, 0.08]]
HEXZ = [('20m', 0.85), ('17m', 0.55), ('15m', 0.35), ('12m', 0.2), ('10m', 0.08)]
HEXK = None
def hex_wires(h, K, g=0.2):
    z0 = h * FT; w = []; ctr = []
    for bi, (b, z) in enumerate(HEXZ):
        blk = [list(v) for v in HEXRAW[9 * bi: 9 * bi + 9]]
        for t in (2, 3):   # corner-to-tip wires (tip listed first): scale from the corner
            c = np.array(blk[t][3:6]); tp = np.array(blk[t][0:3]); blk[t][0:3] = list(c + (tp - c) * K[bi])
        ctr.append(len(w) + 1); w.append(W((0, -g / 2, z + z0), (0, g / 2, z + z0), 5e-4, n=1))
        for v in blk:
            a, bb = list(v[:3]), list(v[3:6])
            for p in (a, bb):
                if abs(abs(p[1]) - 5e-4) < 1e-6 and abs(p[0] - 0.03) < 1e-6: p[1] = np.sign(p[1]) * g / 2; p[0] = 0.0
            w.append(W((a[0], a[1], a[2] + z0), (bb[0], bb[1], bb[2] + z0), 5e-4, fmax=75))
    tl = [(ctr[i], 1, ctr[i + 1], 1, 100, HEXZ[i][1] - HEXZ[i + 1][1]) for i in range(len(ctr) - 1)]
    return w, ctr, tl
def hex_trim():
    global HEXK
    if HEXK: return HEXK
    K = [1.0] * 5
    def Z(KK, b):
        w, ctr, tl = hex_wires(40, KK); return run(deck(w, BANDF[b], (ctr[0], 1), rp=False, tl=tl))['Z']
    for it in range(3):
        for i, (b, _) in enumerate(HEXZ):
            def X(k): KK = list(K); KK[i] = k; return Z(KK, b).imag
            a, c = K[i] * 0.85, K[i]; xa, xc = X(a), X(c)
            for _ in range(6):
                if abs(xc) < 2 or xc == xa: break
                n = c - xc * (c - a) / (xc - xa); a, xa, c = c, xc, max(0.3, min(1.4, n)); xc = X(c)
            K[i] = c
    HEXK = K; return K
def hex_band(o, band):
    w, ctr, tl = hex_wires(o['h'], hex_trim())
    return w, (ctr[0], 1), dict(tl=[list(t) for t in tl])
# G4ZU "bird" Yagi, from K5OHY's 10 m MMANA file (28.15 MHz): straight driven dipole; director and reflector are V's whose apexes
# sit on the boom ends and whose arms reach back toward the driven element. Scaled by wavelength to each band, driven trimmed to X = 0.
BIRDT = {}
def bird_w(f, h, kd):
    s = 28.15 / f; z = h * FT; r = 8e-4; a = 2.496 * s * kd; g = G / 2
    w = [W((0, -g, z), (0, g, z), r, n=1), W((0, g, z), (0, a, z), r), W((0, -g, z), (0, -a, z), r)]
    for sg in (1, -1): w.append(W((2.5405 * s, 0, z), (0.794 * s, sg * 1.7465 * s, z), r))
    for sg in (1, -1): w.append(W((-2.5405 * s, 0, z), (-0.6776 * s, sg * 1.8629 * s, z), r))
    return w
def bird_band(o, band):
    f = BANDF[band]
    if band not in BIRDT:
        def X(k): return run(deck(bird_w(f, 30, k), f, (1, 1), rp=False))['Z'].imag
        a, b = 0.97, 1.0; xa, xb = X(a), X(b)
        for _ in range(8):
            if abs(xb) < 1 or xb == xa: break
            c = b - xb * (b - a) / (xb - xa); a, xa, b, xb = b, xb, c, X(c)
        BIRDT[band] = b
    return bird_w(f, o['h'], BIRDT[band]), (1, 1), {}
DESIGNS = []


def design(id, **kw): DESIGNS.append(dict(id=id, **kw))

design('doublet', bands=['40m', '30m', '20m', '17m', '15m', '12m', '10m'], extra80=88,
       opts=[('len', 'Length', [44, 66, 88, 93, 102, 135], 'ft', 66), ('apex', 'Center height', [15, 20, 25, 30, 35, 40, 45, 50, 55, 60], 'ft', 40), ('shape', 'Shape', ['invv', 'flat', 'whip'], '', 'invv')],
       valid=lambda o: o['shape'] != 'whip' or o['len'] == 44,   # 17 ft whips + 5 ft drops only make a 44 ft doublet
       build=lambda o: doublet(o['len'], o['apex'], o['shape']))
design('edz', bands=['40m', '30m', '20m', '17m', '15m', '12m', '10m'], perband=True,
       opts=[('len', 'Length', ['edz', 'half2'], '', 'edz'), ('h', 'Height', [20, 25, 30, 35, 40, 45, 50, 60], 'ft', 40)],
       build=lambda o: (None, (1, 1), {}), bandbuild=edz_band)
design('lazyh', bands=['40m', '30m', '20m', '17m', '15m', '12m', '10m'], perband=True,
       opts=[('ver', 'Version', ['exp', 'lazy', 'stack'], '', 'exp'), ('h', 'Top wire height', [30, 35, 40, 45, 50, 60, 70], 'ft', 40), ('pl', 'Phasing lines', [600, 450], 'Ω', 600)],
       build=lambda o: (None, (7, 1), {}), bandbuild=lazy_band)
design('dipole', bands=ALLB, perband=True, opts=[('h', 'Center height', [10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100], 'ft', 40), ('shape', 'Shape', ['invv', 'flat'], '', 'invv')],
       build=lambda o: (None, (1, 1), {}), bandbuild=dipole_band)
design('efhw', bands=['40m', '20m', '17m', '15m', '12m', '10m'], extra80=132, opts=[('len', 'Wire', [66, 132], 'ft', 66), ('top', 'High end', [15, 20, 25, 30, 35, 40, 45, 50], 'ft', 40), ('shape', 'Shape', ['invl', 'sloper', 'invv'], '', 'invl')],
       build=lambda o: efhw_trim(o['top'], o['shape'], o['len']))
design('efhwv', bands=['20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('wire', 'Wire', ['res', 'w20'], '', 'res'), ('fh', 'Feed point height', [1, 3, 5], 'ft', 1), ('gnd', 'Ground', ['poor', 'avg', 'good', 'salt'], '', 'avg')],
       build=lambda o: (None, (1, 1), dict(gnd=o['gnd'])), bandbuild=efhwv_band)
design('vertical', bands=['40m', '30m', '20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('base', 'Mount', [0, 1, 4, 8], 'ft', 4), ('nrad', 'Radials', [2, 4, 8, 16, 32], '', 2), ('gnd', 'Ground', ['poor', 'avg', 'good', 'salt'], '', 'avg')],
       build=lambda o: (None, (1, 1), dict(gnd=o['gnd'])), bandbuild=vertical_band)
design('loop', bands=['40m', '30m', '20m', '17m', '15m', '12m', '10m'], extra80=280, extra80k='size', opts=[('size', 'Loop size', [140, 280], 'ft of wire', 140), ('shape', 'Shape', ['square', 'triangle'], '', 'square'), ('h', 'Height', [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60], 'ft', 40), ('feed', 'Feed point', ['side', 'corner'], '', 'side')],
       build=lambda o: loop40(o['h'], o['size'], o['shape'], o['feed']))
design('halfsquare', bands=['30m', '20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('top', 'Top wire height', [20, 25, 30, 35, 40, 45, 50], 'ft', 40)],
       build=lambda o: (None, (2, 1), {}), bandbuild=halfsquare_band)

design('linked', bands=ALLB, perband=True, opts=[('apex', 'Center height', [15, 20, 25, 30, 35, 40, 45, 50], 'ft', 40), ('shape', 'Shape', ['invv', 'flat'], '', 'invv')],
       build=lambda o: (None, (1, 1), {}), bandbuild=linked_band)
design('efrw', bands=['40m', '30m', '20m', '17m', '15m', '12m', '10m'], extra80=71, opts=[('len', 'Wire length', [29, 35.5, 41, 53, 58, 71, 107], 'ft', 35.5), ('shape', 'Shape', ['invl', 'sloper'], '', 'sloper'), ('top', 'High end', [15, 20, 25, 30, 35, 40], 'ft', 40)],
       build=lambda o: efrw(o['len'], o['shape'], o['top']))
design('delta', bands=['40m', '30m', '20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('feed', 'Feed point', ['apex', 'corner', 'bottom'], '', 'apex'), ('bottom', 'Bottom wire height', [3, 5, 8, 10, 15, 20], 'ft', 15), ('gnd', 'Ground', ['poor', 'avg', 'good', 'salt'], '', 'avg')],
       build=lambda o: (None, (1, 1), dict(gnd=o['gnd'])), bandbuild=lambda o, b: delta_trim(o['bottom'], o['feed'], f=BANDF[b]))
design('array', bands=['20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('nel', 'Elements', [2, 3], '', 2), ('sp', 'Spacing', [0.1, 0.15, 0.2, 0.25], 'λ', 0.2), ('gnd', 'Ground', ['poor', 'avg', 'good', 'salt'], '', 'avg')],
       build=lambda o: (None, (5, 1), dict(gnd=o['gnd'])), bandbuild=array_band)
design('rybakov', bands=['40m', '30m', '20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('len', 'Wire length', [17.5, 20, 25, 29, 35.5, 43], 'ft', 25), ('mount', 'Radials', ['ground', 'raised'], '', 'raised'), ('nrad', 'How many radials', [1, 2, 4, 8, 16], '', 1), ('gnd', 'Ground', ['poor', 'avg', 'good', 'salt'], '', 'avg')],
       build=lambda o: (None, (1, 1), dict(gnd=o['gnd'])), bandbuild=ryb_band)
design('challenger', bands=['20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('base', 'Base height', [1, 2, 3, 4], 'ft', 4), ('gnd', 'Ground', ['poor', 'avg', 'good', 'salt'], '', 'avg')],
       build=lambda o: (None, (1, 1), dict(gnd=o['gnd'])), bandbuild=chal_band)
design('coastal', bands=['20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('cx', 'Coax', ['25', '50', 'choke'], '', '25'), ('low', 'Radial', [3, 11, 17], 'ft', 3), ('fh', 'Feed point height', [4, 6, 10], 'ft', 4), ('gnd', 'Ground', ['poor', 'avg', 'good', 'salt'], '', 'avg')],
       build=lambda o: (None, (1, 1), dict(gnd=o['gnd'])), valid=lambda o: o['gnd'] != 'salt' or o['cx'] == 'choke',   # NEC-2 doesn't converge for a wire 6 mm over salt water
       bandbuild=coastal_band)
design('marauder', bands=['20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('gnd', 'Ground', ['poor', 'avg', 'good', 'salt'], '', 'avg')],
       build=lambda o: (None, (1, 1), dict(gnd=o['gnd'])), bandbuild=marauder_band)

design('vdipole', bands=['30m', '20m', '17m', '15m', '12m', '10m'], perband=True,
       opts=[('len', 'Length', ['res', 22, 26, 33, 44], 'ft', 'res'), ('bottom', 'Bottom end height', [3, 6, 10], 'ft', 6), ('gnd', 'Ground', ['poor', 'avg', 'good', 'salt'], '', 'avg')],
       build=lambda o: (None, (1, 1), dict(gnd=o['gnd'])),
       bandbuild=lambda o, b: vdipole_band(o, b) if o['len'] == 'res' else vdoublet(o['bottom'], o['len']))
design('moxon', bands=['20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('h', 'Height', [10, 15, 20, 25, 30, 35, 40], 'ft', 30)],
       build=lambda o: (None, (1, 1), {}), bandbuild=moxon_band)
design('wyagi', bands=['20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('nel', 'Elements', [2, 3], '', 2), ('boom', 'Boom', ['ideal', 6, 8], 'ft', 'ideal'), ('shape', 'Elements shape', ['flat', 'vee'], '', 'flat'), ('h', 'Height', [10, 15, 20, 25, 30, 35, 40], 'ft', 30)],
       build=lambda o: (None, (1, 1), {}), bandbuild=wyagi_band)
design('hexbeam', bands=['20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('h', 'Height', [10, 15, 20, 25, 30, 35, 40], 'ft', 30)],
       build=lambda o: (None, (1, 1), {}), bandbuild=hex_band)
design('bird', bands=['20m', '17m', '15m', '12m', '10m'], perband=True, opts=[('h', 'Height', [10, 15, 20, 25, 30, 35, 40], 'ft', 30)],
       build=lambda o: (None, (1, 1), {}), bandbuild=bird_band)
def kv(v): return ('%d' % v if float(v).is_integer() else repr(v)) if isinstance(v, float) else str(v)   # match JavaScript String(v)
def key(o): return '|'.join(kv(o[k]) for k in sorted(o))

import os
ONLY = os.environ.get('ONLY')
OUTF = os.path.join(HERE, 'classic.json')
OUT = json.load(open(OUTF)) if ONLY else {}
def save():   # atomic: write a temp file, then rename over the old one
    split_ground(OUT)
    tmp = OUTF + '.tmp'; json.dump(OUT, open(tmp, 'w'), separators=(',', ':')); os.replace(tmp, OUTF)
for d in DESIGNS:
    if ONLY and d['id'] not in ONLY.split(','): continue
    names = [x[0] for x in d['opts']]
    combos = [dict(zip(names, vals)) for vals in itertools.product(*[x[2] for x in d['opts']])]
    combos = [o for o in combos if d.get('valid', lambda o: True)(o)]
    geos = {}
    def one(o):
        w, ex, info = d['build'](o)
        bands = (['80m'] if d.get('extra80') and o[d.get('extra80k', 'len')] >= d['extra80'] else []) + list(d['bands'])   # extra80 = shortest length that gets 80 m
        gk = info.pop('gnd', 'avg'); gp = GROUNDS[gk]; info['gnd'] = [gp[0], gp[1] * 1000]
        pack = lambda w: [[round(v, 3) for v in a + b] + [r, n] for a, b, r, n in w]
        if d.get('perband'):
            res, wb, tlb = {}, {}, {}
            tl = None
            for b in bands:
                r_ = d['bandbuild'](o, b)
                if r_ is None: continue   # not buildable on this band with these options
                wv, ex, bi = r_; tl = bi.get('tl'); res[b] = analyse(wv, BANDF[b], ex, gp, tl=tl or ()); wb[b] = pack(wv)
                if 'eff' in bi:   # Lazy-H: lossy phasing lines (NEC's line cards are lossless), and line lengths that change with the band
                    res[b]['Z'] = [round(bi['Z'].real, 1), round(bi['Z'].imag, 1)]; res[b]['pl'] = round(bi['eff'], 4); tlb[b] = [t[:5] + [round(t[5], 4)] for t in tl]
            return key(o), dict(w=wb.get('20m') or next(iter(wb.values())), wb=wb, ex=list(ex), info=info, b=res, **({'tlb': tlb} if tlb else {'tl': tl} if tl else {}))
        res = {b: analyse(w, BANDF[b], ex, gp) for b in bands}
        return key(o), dict(w=pack(w), ex=list(ex), info=info, b=res)
    if d['id'] == 'hexbeam': hex_trim()
    if d['id'] == 'efhwv':
        with ThreadPoolExecutor(4) as pool: list(pool.map(lambda a: efhwv_band(dict(wire='res', fh=a[0]), a[1]), [(fh, b) for fh in (1, 3, 5) for b in d['bands']]))
    if d['id'] == 'bird':
        for b in d['bands']: bird_band({'h': 30}, b)
    if d['id'] == 'marauder':
        for b in d['bands']: marauder_band({}, b)
    if d['id'] == 'wyagi':   # tune serially first so the worker threads share one cache
        with ThreadPoolExecutor(4) as pool: list(pool.map(lambda a: wy_tune(*a), [(b, bm, n, v) for b in d['bands'] for bm in ('ideal', 6, 8) for n in (2, 3) for v in (False, True)]))
    with ThreadPoolExecutor(4) as pool:
        for k, v in pool.map(one, combos): geos[k] = v
    if d['id'] == 'vertical':   # reflection-only ground can't take wires 1 in up: borrow the 1 ft model's split and MMANA-style figures
        for k, v in geos.items():
            if k.startswith('0|'):
                ref = geos['1|' + k[2:]]
                for b in v['b']: v['b'][b]['hemiS'] = ref['b'][b]['hemiS']; v['b'][b]['mm'] = ref['b'][b]['mm']; v['b'][b]['mmBorrowed'] = 1
    OUT[d['id']] = dict(opts=[dict(k=k, label=l, vals=v, unit=u, dflt=df) for k, l, v, u, df in d['opts']], geos=geos)
    g0 = geos[key({x[0]: x[4] for x in d['opts']})]
    save()
    print(d['id'], len(geos), {b: (r['Z'], r['gmax'], r['to']) for b, r in g0['b'].items()}, flush=True)
save()
print('bytes', len(json.dumps(OUT, separators=(',', ':'))))
# after a rebuild, run: python3 add_az.py classic.json  (adds azimuth cuts at 25, 30, 45, 60, 75 deg elevation for the angle pickers)
