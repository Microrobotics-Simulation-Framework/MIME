"""cas.py: held-out cases from one seed. Two spheres (radii 3 and 7) in the box [-8, 8]^3 of unit cells.
a0..a31: gap 0.03; g0..g11: gap 0.01; v0..v3 with _3, _6, _9: a lattice vertex just inside the fluid by 1e-3, 1e-6, 1e-9 (v0, v1 at the inner sphere, v2, v3 at the outer one). Other names: casetab, cases3."""
import re, numpy as np, casetab, cases3
SEED = 10858825
g = np.random.default_rng(SEED); OFF = g.random((44, 3)); DIR = g.standard_normal((44, 3)); DIR /= np.linalg.norm(DIR, axis=1)[:, None]
def birth(q, seed=SEED):
    r = np.random.default_rng([seed, q])
    while True:
        off = r.random(3); d = r.standard_normal(3); d /= np.linalg.norm(d); u = r.standard_normal(3); u /= np.linalg.norm(u); R, C = (3., off + 3.97 * d) if q < 2 else (7., off); X = C + R * u; v = np.round(X)
        if abs(u).min() < .25 or abs(X - off - 6.985 * d).max() < 4.5: continue                    # the vertex stays on the coarsest level, the wall is oblique there
        base = off + v - X                                                                          # the vertex exactly on the wall
        if abs(base).max() < .99: return base, d, u, v
BIR = [birth(q) for q in range(4)]
SEED2 = 11042255                                                      # the second set: b0..b31, e0..e11, w0..w3 as a, g, v
g = np.random.default_rng(SEED2); OFF2 = g.random((44, 3)); DIR2 = g.standard_normal((44, 3)); DIR2 /= np.linalg.norm(DIR2, axis=1)[:, None]; BIR2 = [birth(q, SEED2) for q in range(4)]
def depth(k):
    """the depth measurements' rigs, named x + family + pose + _ + levels: b gap 0.03; c gap 0.03 x 2^(3 - L); d1..d3 = b with the lattice shifted. Pose 100 + p: the set of seed 40521"""
    m = re.fullmatch(r'x(b|c|d1|d2|d3)p(\d+)_(\d)', k); f, p, L = m[1], int(m[2]), int(m[3]); n, s = (12, 40521) if p >= 100 else (24, 30312); r = np.random.default_rng(s); off = r.random((n, 3))[p % 100]; d = r.standard_normal((n, 3))[p % 100]; d = d / np.linalg.norm(d)
    return off - dict(d1=.03, d2=.11, d3=.29).get(f, 0.) * np.array([1.0, 0.6180339887498949, 0.4142135623730951]), d, 4 - (.03 * 2.**(3 - L) if f == 'c' else .03)
def case(k):
    """off, d, ecc; inside: room between the outer sphere and the box"""
    m = re.fullmatch(r'([agbe])(\d+)', k); b = re.fullmatch(r'([vw])(\d)_(\d)', k)
    if m: i = int(m[2]) + (32 if m[1] in 'ge' else 0); off, d = (OFF[i], DIR[i]) if m[1] in 'ag' else (OFF2[i], DIR2[i]); ecc = 3.99 if m[1] in 'ge' else 3.97
    elif b: base, d, u, v = (BIR if b[1] == 'v' else BIR2)[int(b[2])]; s = 10.**-int(b[3]); off = base + (-s if int(b[2]) < 2 else s) * u; ecc = 3.97      # inner: |v - c| = 3 + s; outer: |v - c| = 7 - s
    elif re.fullmatch(r'x\w+p\d+_\d', k): off, d, ecc = depth(k)
    elif k in casetab.CASES: c = casetab.CASES[k]; off, d, ecc = c['off'], c['d'], c['ecc']
    else: c = cases3.case(k + 'L3'); off, d, ecc = c['off'], c['d'], c['ecc']
    off = np.array(off, float); return dict(off=off, d=np.array(d, float), ecc=float(ecc), inside=float(1 - abs(off).max()), nest=off + (ecc + 3 + (4 - ecc) / 2) * np.array(d, float))
if __name__ == '__main__':
    for k in ['b%d' % i for i in range(32)] + ['e%d' % i for i in range(12)] + ['w%d_%d' % (q, s) for q in range(4) for s in (3, 6, 9)] + 'xd1p5_3 xd2p5_4 xbp0_3 xcp1_4 xbp107_4 xcp109_7'.split() + ['a%d' % i for i in range(32)] + ['g%d' % i for i in range(12)] + ['v%d_%d' % (q, s) for q in range(4) for s in (3, 6, 9)] + 'n8 n11 n17 n19 n21 o7 xa_z xe_m6 xe_m9 d3s1 d5s1 d5s3'.split(): c = case(k); print(k, c['off'], c['ecc'], 'room %.3f' % c['inside'])
