# Adds azimuth cuts at 25, 30, 45, 60 and 75 deg elevation (azE['25'], azE['30']) to classic.json without rerunning the whole library.
import os, sys, json, subprocess, tempfile, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import loop
BANDF = {'80m': 3.6, '60m': 5.35, '40m': 7.15, '30m': 10.12, '20m': 14.15, '17m': 18.1, '15m': 21.2, '12m': 24.94, '10m': 28.4}
EL = [20, 25, 30, 45, 60, 75]
def deck(w, f, ex, gnd, tl=()):
    D = ['CM x', 'CE'] + [f"GW {i} {int(n)} {a:.4f} {b:.4f} {c:.4f} {d:.4f} {e:.4f} {g:.4f} {r}" for i, (a, b, c, d, e, g, r, n) in enumerate(w, 1)]
    D += ['GE 1', 'LD 5 0 0 0 5.8E7', f"GN 2 0 0 0 {gnd[0]} {gnd[1] / 1000}"] + [f"TL {a} {b} {c} {d} {z} {l:.4f} 0 0 0 0" for a, b, c, d, z, l in tl] + [f"EX 0 {ex[0]} {ex[1]} 0 1 0", f"FR 0 1 0 0 {f} 0",
          "RP 0 12 72 1000 15 0 5 5 0 0", "EN"]
    return '\n'.join(D) + '\n'
def run(job):
    w, f, ex, gnd, tl = job
    with tempfile.TemporaryDirectory() as t:
        open(f"{t}/a.nec", "w").write(deck(w, f, ex, gnd, tl))
        subprocess.run(['nec2c', "-i", f"{t}/a.nec", "-o", f"{t}/a.out"], check=True, capture_output=True)
        p = loop.parse(open(f"{t}/a.out").read())['pat']
    return {str(e): [round(max(gg, -30), 1) for th, ph, _, _, gg in p.tolist() if abs(th - (90 - e)) < 1e-6 and ph % 5 == 0] for e in EL}
F = sys.argv[1]; LIM = int(sys.argv[2]) if len(sys.argv) > 2 else 0
D = json.load(open(F)); jobs = []
ONLY = os.environ.get('ONLY')   # same as gen4.py: just these designs
for did, d in D.items():
    if ONLY and did not in ONLY.split(','): continue
    for k, g in d['geos'].items():
        gnd = g['info'].get('gnd', [13, 5.0])
        for b, r in g['b'].items():
            jobs.append((r, ((g.get('wb') or {}).get(b) or g['w'], BANDF[b], g['ex'], gnd, (g.get('tlb') or {}).get(b) or g.get('tl') or ())))
if LIM: jobs = jobs[::max(1, len(jobs) // LIM)][:LIM]
t0 = time.time(); bad = 0
with ThreadPoolExecutor(4) as pool:
    for (r, _), cuts in zip(jobs, pool.map(run, [j for _, j in jobs])):
        old = r['azE'].get('20')
        if old and max(abs(a - b) for a, b in zip(old, cuts['20'])) > 0.15:
            bad += 1; print('mismatch', round(max(abs(a - b) for a, b in zip(old, cuts['20'])), 2), _[1], flush=True)
        [r['azE'].__setitem__(k, cuts[k]) for k in ('25', '30', '45', '60', '75')]
print('jobs', len(jobs), 'mismatch@20', bad, 'sec', round(time.time() - t0, 1))
if not LIM:
    json.dump(D, open(F + '.tmp', 'w'), separators=(',', ':')); os.replace(F + '.tmp', F)
