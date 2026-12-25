"""cas.py: held-out cases from one seed. Two spheres (radii 3 and 7) in the box [-8, 8]^3 of unit cells.
p0..p31: gap 0.03; q0..q11: gap 0.01; y0..y3 with _3, _6, _9: a lattice vertex just inside the fluid by 1e-3, 1e-6, 1e-9 (y0, y1 at the inner sphere, y2, y3 at the outer one). Other names: casetab, cases3."""
import re, numpy as np, casetab, cases3
SEED = 48629511
g = np.random.default_rng(SEED); OFF = g.random((44, 3)); DIR = g.standard_normal((44, 3)); DIR /= np.linalg.norm(DIR, axis=1)[:, None]
def birth(q):
    r = np.random.default_rng([SEED, q])
    while True:
        off = r.random(3); d = r.standard_normal(3); d /= np.linalg.norm(d); u = r.standard_normal(3); u /= np.linalg.norm(u); R, C = (3., off + 3.97 * d) if q < 2 else (7., off); X = C + R * u; v = np.round(X)
        if abs(u).min() < .25 or abs(X - off - 6.985 * d).max() < 4.5: continue                    # the vertex stays on the coarsest level, the wall is oblique there
        base = off + v - X                                                                          # the vertex exactly on the wall
        if abs(base).max() < .99: return base, d, u, v
BIR = [birth(q) for q in range(4)]
def case(k):
    """off, d, ecc; inside: room between the outer sphere and the box"""
    m = re.fullmatch(r'([pq])(\d+)', k); b = re.fullmatch(r'y(\d)_(\d)', k)
    if m: i = int(m[2]) + (32 if m[1] == 'q' else 0); off, d, ecc = OFF[i], DIR[i], 3.99 if m[1] == 'q' else 3.97
    elif b: base, d, u, v = BIR[int(b[1])]; s = 10.**-int(b[2]); off = base + (-s if int(b[1]) < 2 else s) * u; ecc = 3.97      # inner: |v - c| = 3 + s; outer: |v - c| = 7 - s
    elif k in casetab.CASES: c = casetab.CASES[k]; off, d, ecc = c['off'], c['d'], c['ecc']
    else: c = cases3.case(k + 'L3'); off, d, ecc = c['off'], c['d'], c['ecc']
    off = np.array(off, float); return dict(off=off, d=np.array(d, float), ecc=float(ecc), inside=float(1 - abs(off).max()), nest=off + (ecc + 3 + (4 - ecc) / 2) * np.array(d, float))
