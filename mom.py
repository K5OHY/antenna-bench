"""Second antenna solver, used where NEC-2 can't be trusted (wires a few mm above salt water) and to cross-check it elsewhere.
Thin-wire moment method over real ground. It shares no code or formulation with NEC-2: mixed-potential integral equation, triangle basis (Galerkin), Sommerfeld integrals evaluated by direct quadrature
and tabulated on a grid fine enough to resolve the skin depth (6 cm in sea water at 14 MHz). e^{+jwt}."""
import numpy as np
from scipy.special import j0, jv
from scipy.interpolate import RectBivariateSpline
c0 = 299792458.0; mu0 = 4e-7 * np.pi; eps0 = 1 / (mu0 * c0 ** 2)
GL = np.polynomial.legendre.leggauss
class Ground:
    def __init__(s, f, eps, sig, hmin, hmax, rmax, nr=90, nh=40):
        s.w = 2e6 * np.pi * f; s.k0 = k0 = s.w / c0; s.n2 = eps - 1j * sig / (s.w * eps0); s.c = (s.n2 - 1) / (s.n2 + 1)
        s.h = np.geomspace(hmin * 0.98, max(hmax * 1.02, hmin * 2), nh); s.r = np.r_[0, .012 * np.sinh(np.linspace(0, np.arcsinh(rmax * 1.03 / .012), nr)[1:])]
        k1 = abs(k0 * np.sqrt(s.n2)); T = np.zeros((4, nr, nh), complex); x, wx = GL(10)
        kmax = 26 / s.h[0]
        for i, r in enumerate(s.r):
            dk = np.pi / max(r, 1e-9)
            # contour: half sine from 0 to 2.5 k0 above the real axis (singularities lie below), then real axis
            a = 2.5 * k0; n = int(np.ceil(a / min(dk, a / 8))); t = np.linspace(0, 1, n + 1); tt = (t[:-1, None] + (x + 1) / 2 * np.diff(t)[:, None]).ravel(); ww = (wx / 2 * np.diff(t)[:, None]).ravel()
            bump = min(.35 * k0, 1.0 / max(r, 1e-9)); K = [a * tt + 1j * bump * np.sin(np.pi * tt)]; WW = [ww * (a + 1j * bump * np.pi * np.cos(np.pi * tt))]
            e = [a]
            while e[-1] < kmax: e.append(e[-1] + min(dk, .25 * e[-1]))
            e = np.array(e); K.append((e[:-1, None] + (x + 1) / 2 * np.diff(e)[:, None]).ravel()); WW.append((wx / 2 * np.diff(e)[:, None]).ravel())
            K = np.concatenate(K); WW = np.concatenate(WW)
            J = np.where(np.abs(K.imag) > 0, jv(0, K * r), j0(K.real * r)) * K * WW
            u0 = np.sqrt(K * K - k0 ** 2 + 0j); u1 = np.sqrt(K * K - k0 ** 2 * s.n2 + 0j)
            u0 = np.where(u0.real < 0, -u0, u0); u1 = np.where(u1.real < 0, -u1, u1)
            D = s.n2 * u0 + u1; W = 2 * (s.n2 - 1) / ((u0 + u1) * D)
            F = np.array([(u0 - u1) / (u0 + u1) / u0, (s.n2 * u0 - u1) / D / u0 - u0 * W, ((2 * u0 - s.n2 * u0 - u1) / D + s.c) / u0, W]) * J
            for j0_ in range(0, K.size, 20000): T[:, i] += F[:, j0_:j0_ + 20000] @ np.exp(-np.outer(u0[j0_:j0_ + 20000], s.h))
        X = np.arcsinh(s.r / .012); Y = np.log(s.h); R = np.sqrt(s.r[:, None] ** 2 + (s.h + .05) ** 2); P = np.exp(1j * k0 * R) * R
        s.sp = [(RectBivariateSpline(X, Y, (t * P).real), RectBivariateSpline(X, Y, (t * P).imag)) for t in T]
    def __call__(s, rho, h):
        X = np.arcsinh(rho / .012); Y = np.log(h); R = np.sqrt(rho ** 2 + (h + .05) ** 2); P = np.exp(-1j * s.k0 * R) / R
        return [(a.ev(X, Y) + 1j * b.ev(X, Y)) * P for a, b in s.sp]
def lin(P, A, t, L, a):
    """analytic int ds'/R and int s'/R (s' from 0 to L) along segments A + s' t, reduced kernel radius a"""
    d = P - A; s = (d * t).sum(-1); q2 = np.maximum((d * d).sum(-1) - s * s, 0) + a * a; q = np.sqrt(q2)
    I0 = np.arcsinh((L - s) / q) + np.arcsinh(s / q); R2 = np.sqrt((L - s) ** 2 + q2); R1 = np.sqrt(s * s + q2)
    return I0, R2 - R1 + s * I0
class Antenna:
    """wires: (a, b, radius, group). Radials that are rotated copies share a group number > 0 and carry equal current."""
    def __init__(s, wires, f, eps, sig, seg, nq=4, sigw=5.8e7, tab=None):
        A = []; T = []; L = []; Ra = []; grp = []; nodes = {}; sn = []
        def nd(p): return nodes.setdefault(tuple(np.round(p, 5)), len(nodes))
        s.feedlen = np.linalg.norm(np.subtract(wires[0][1], wires[0][0]))
        for wi, (a, b, r, g, copy) in enumerate(wires):
            a, b = np.array(a, float), np.array(b, float); ln = np.linalg.norm(b - a); n = max(2, int(np.ceil(ln / seg)))
            for i in range(n):
                p, q = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
                A.append(p); T.append((b - a) / ln); L.append(ln / n); Ra.append(r); sn.append((nd(p), nd(q))); grp.append((g, i, copy, wi))
        s.A = A = np.array(A); s.T = T = np.array(T); s.L = L = np.array(L); Ra = np.array(Ra); N = len(L); s.grp = grp
        # segment end currents (I at start, I at end) as linear map of unknowns; unknown per orbit
        adj = {}
        for i, (p, q) in enumerate(sn): adj.setdefault(p, []).append((i, 0)); adj.setdefault(q, []).append((i, 1))
        first = {}
        for i, g in enumerate(grp): first.setdefault(g[:2], i)
        mult = {}
        for g in grp: mult[g[:2]] = mult.get(g[:2], 0) + 1
        seen = {}
        for nn, l in adj.items():
            if len(l) == 1: continue
            if len(l) == 2 and mult[grp[l[0][0]][:2]] == mult[grp[l[1][0]][:2]]:   # plain joint; rotated copies share one unknown
                (i, e), (j, g) = sorted(l, key=lambda v: (grp[v[0]][:2], v[1])); b = seen.setdefault((grp[i][:2], e, grp[j][:2], g), [])
                b += [(i, e, 1 if e == 1 else -1), (j, g, -1 if g == 1 else 1)]     # current flows in through i, out through j
            else:   # junction: one unknown per orbit, all returning through the first wire segment
                i0, e0 = min(l); orb = {}
                for i, e in l:
                    if (i, e) != (i0, e0): orb.setdefault((grp[i][:2], e), []).append((i, e))
                for o, m in orb.items():
                    b = seen.setdefault((nn, o), [])
                    for i, e in m: b += [(i, e, (1 if e == 0 else -1) / len(m)), (i0, e0, (1 if e0 == 1 else -1) / len(m))]
        M = np.zeros((2 * N, len(seen)))
        for c, b in enumerate(seen.values()):
            for i, e, v in b: M[2 * i + e, c] += v
        s.M = M; w = 2e6 * np.pi * f; k = w / c0; s.w = w; s.k = k
        x, wx = GL(nq); x = (x + 1) / 2; wx = wx / 2
        Q = A[:, None] + x[None, :, None] * (T * L[:, None])[:, None]; s.Q = Q
        zmin = Q[..., 2].min(); zmax = Q[..., 2].max(); rmax = np.linalg.norm(Q.reshape(-1, 1, 3)[:, :, :2] - Q.reshape(1, -1, 3)[:, :, :2], axis=-1).max() if N * nq < 3000 else 2 * np.abs(Q[..., :2]).max() * 1.05
        s.g = G = tab or Ground(f, eps, sig, 2 * zmin, 2 * zmax, max(rmax, 1))
        rep = np.array([i for i, g in enumerate(grp) if first[g[:2]] == i]); mu = np.array([mult[grp[i][:2]] for i in rep])
        # rows only for one member of each orbit, times multiplicity (by symmetry)
        nr = len(rep); Zs = np.zeros((2 * nr, 2 * N), complex); phi = np.stack([1 - x, x])   # end-current shape functions
        Am = A * [1, 1, -1]; Tm = T * [1, 1, -1]; cA = mu0 / (4 * np.pi); cP = 1 / (1j * w * 4 * np.pi * eps0)
        th = T * [1, 1, 0]; sg = np.array([-1., 1.])
        for a_, i in enumerate(rep):
            P = Q[i]; d = P[None, :, None] - Q[:, None]      # N, nq(test), nq(src)
            rho = np.hypot(d[..., 0], d[..., 1]); h = P[None, :, None, 2] + Q[:, None, :, 2]; rh = np.sqrt(rho ** 2 + Ra[i] ** 2)
            R = np.sqrt((d ** 2).sum(-1) + Ra[i] ** 2); Ri = np.sqrt(rh ** 2 + h ** 2)
            S1, S2, S3, S4 = G(rh, h)
            g0 = (np.exp(-1j * k * R) - 1) / R; gi = -G.c * (np.exp(-1j * k * Ri) - 1) / Ri
            I0, I1 = lin(P[None], A[:, None], T[:, None], L[:, None], np.maximum(Ra[i], Ra)[:, None]); J0_, J1 = lin(P[None], Am[:, None], Tm[:, None], L[:, None], Ra[i])
            wL = wx * 1.0
            hh = (th[i] * th).sum(-1); zz = T[i, 2] * T[:, 2]
            def sm(F): return np.einsum('npq,ep,gq,p,q,n->neg', F, phi, phi, wL, wL, L * L[i])
            # direct 1/R parts, analytic in the source
            src = np.stack([I0 - I1 / L[:, None], I1 / L[:, None]], -1); D = np.einsum('npg,ep,p->neg', src, phi, wL) * L[i]
            Az = (hh + zz)[:, None, None] * (sm(g0) + D) + hh[:, None, None] * sm(S1) + zz[:, None, None] * sm(S2)
            # A_z <- I' S4 (test t_z), and its mirror term in the potential
            Ip = sg[None, None, :] / L[:, None, None]
            t4 = T[i, 2] * np.einsum('npq,ep,p,q,n->ne', S4, phi, wL, wL, L * L[i])[:, :, None] * Ip
            p4 = T[:, 2][:, None, None] * np.einsum('npq,gq,p,q,n->ng', S4, phi, wL, wL, L * L[i])[:, None, :] * (sg / L[i])[None, :, None]
            q = (np.einsum('npq,p,q,n->n', g0 + gi + S3, wL, wL, L * L[i]) + ((I0 - G.c * J0_) * wL).sum(-1) * L[i])[:, None, None] * (sg / L[i])[None, :, None] * Ip
            Zb = 1j * w * cA * (Az + t4 + p4) + cP * q      # = -<T,E_scattered>
            if sigw: 
                zw = (1 + 1j) * np.sqrt(w * mu0 / (2 * sigw)) / (2 * np.pi * Ra[i]); Zb[i] += zw * L[i] * np.einsum('ep,gp,p->eg', phi, phi, wL)
            Zs[2 * a_:2 * a_ + 2] = mu[a_] * Zb.transpose(1, 0, 2).reshape(2, 2 * N)
        rr = np.stack([2 * rep, 2 * rep + 1], 1).ravel(); Zm = M[rr].T @ Zs @ M
        # applied field spread evenly over the feed wire (as NEC's EX 0 does over its segment)
        v = np.zeros(2 * N)
        for i, g in enumerate(grp):
            if g[3] == 0: v[2 * i:2 * i + 2] = L[i] / 2 / s.feedlen
        V = M.T @ v; I = np.linalg.solve(Zm, V.astype(complex)); s.asym = abs(Zm - Zm.T).max() / abs(Zm).max()
        s.I = M @ I; s.Y = V @ I; s.Z = 1 / s.Y; s.Pin = .5 * s.Y.real; s.cond = 0
        zwr = np.sqrt(w * mu0 / (2 * sigw)) / (2 * np.pi * Ra) if sigw else 0 * Ra
        Ie = s.I.reshape(N, 2); s.cond = float((.5 * zwr * L * ((abs(Ie) ** 2).sum(1) + (Ie[:, 0] * Ie[:, 1].conj()).real) / 3).sum() / s.Pin); s.wx = wx; s.phi = phi
    def gain(s, th, ph):
        """gain (linear) at zenith angle th, azimuth ph arrays (radians): returns th x ph"""
        I = np.einsum('ne,ep->np', s.I.reshape(-1, 2), s.phi) * s.wx * s.L[:, None]; out = np.zeros((len(th), len(ph)))
        cp, sp = np.cos(ph), np.sin(ph); x, y = s.Q[..., 0].ravel(), s.Q[..., 1].ravel(); tx, ty, tz = np.repeat(s.T, s.Q.shape[1], 0).T[:, :, None]
        for a, t in enumerate(th):
            ct, st = np.cos(t), np.sin(t); q = np.sqrt(s.g.n2 - st ** 2); rv = (s.g.n2 * ct - q) / (s.g.n2 * ct + q); rt = (ct - q) / (ct + q)
            ep = np.exp(1j * s.k * s.Q[..., 2] * ct); em = np.exp(-1j * s.k * s.Q[..., 2] * ct)
            e = np.exp(1j * s.k * st * (x[:, None] * cp + y[:, None] * sp)) * I.ravel()[:, None]; em = em.ravel()[:, None]; ep = ep.ravel()[:, None]
            Et = (e * ((tx * cp + ty * sp) * ct * (ep - rv * em) - tz * st * (ep + rv * em))).sum(0); Ep = (e * (ty * cp - tx * sp) * (ep + rt * em)).sum(0)
            out[a] = (s.w * mu0 / (4 * np.pi)) ** 2 * (abs(Et) ** 2 + abs(Ep) ** 2) / (2 * 376.73) * 4 * np.pi / s.Pin
        return out
    def hemi(s, nth=24, nph=36):
        # substitute so the strip next to the horizon (pseudo-Brewster region over salt water) is well sampled
        x, w = GL(nth); x = (x + 1) / 2; w = w / 2; el = np.pi / 2 * x ** 2; dw = np.pi / 2 * 2 * x * w * np.cos(el)
        ph = np.arange(nph) * 2 * np.pi / nph; return float((s.gain(np.pi / 2 - el, ph).mean(1) * dw).sum() / 2)
