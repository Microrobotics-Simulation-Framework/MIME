"""dcases.py: placements and special geometries by name. Everything drawn here comes from one seed.
B0..B19 small pieces: a sphere passes a lattice vertex, edge or plane by a depth of 1e-2 to 1e-12 of a cell. F0..F14 long thin films. O0..O19 ordinary. M0..M9 ordinary with a mass term. T<width>L<levels>F or N: made throats, flux forced through or not. Other names: known cases of the two tables."""
import re, os, numpy as np
import acases, gcase
SEED = int(os.environ.get('SEED', '0'))
def rng(k, i): return np.random.default_rng((SEED, k, i))
def pose(k, i): g = rng(k, i); o = g.random(3); d = g.standard_normal(3); return o, d / np.linalg.norm(d), g
def inside(off, d, ecc, a=3., b=7.): return float(8 - abs(np.asarray(off)).max() - b)
def born(i):
    kind = ('vertex of the outer wall', 'vertex of the body', 'edge of the outer wall', 'plane of the outer wall')[i % 4]; dl = 10.**-(2 + (i * 11 // 20)); gap = .03; L = 3
    for t in range(200):
        o, d, g = pose(1, 1000 * t + i); ecc = 4 - gap; body = 'body' in kind; c = o + ecc * d if body else o; R = 3. if body else 7.
        if 'plane' in kind: a = int(np.argmin(abs(d))); off = o.copy(); off[a] += np.round(c[a] + R) + (-R + dl) - c[a]; off = np.asarray(off); n = np.eye(3)[a]
        else:
            q = np.stack(np.meshgrid(*3 * [np.arange(-8, 9.)], indexing='ij'), -1).reshape(-1, 3)
            if 'edge' in kind: a = int(np.argmin(abs(d))); q = q[q[:, a] == 0]; q[:, a] = c[a]
            v = q - c; r = np.linalg.norm(v, axis=1); u = v / np.maximum(r, 1e-9)[:, None]; m = np.sort(abs(u), axis=1)[:, 1 if 'edge' in kind else 0]; ok = (m > .3) & (u @ d < .5) & (r > 0)
            if not ok.any(): continue
            j = np.flatnonzero(ok)[np.argmin(abs(r - R)[ok])]; want = R + dl if body else R - dl; off = o + u[j] * (r[j] - want)
        if inside(off, d, ecc) > 1e-3: return dict(off=off, d=d, ecc=ecc, L=L, kind=kind, depth=dl)
    raise ValueError(i)
def case(k):
    c = dict(a=3., b=7., h=1., hw=None, nest=None, mass=0.)
    if m := re.fullmatch(r'B(\d+)', k): c.update(born(int(m[1])))
    elif m := re.fullmatch(r'[OM](\d+)', k):
        i = int(m[1]); t = 0
        while True:
            o, d, g = pose(2 if k[0] == 'O' else 3, 100 * t + i); o = o - .5; t += 1                      # the vessel's centre within half a cell of the lattice's
            if inside(o, d, 0) > 1e-3: break
        if k[0] == 'O': c.update(off=o, d=d, ecc=4 - (.3, .1, .03, .01)[i % 4], L=(3, 5)[i // 4 % 2])
        else: c.update(off=o, d=d, ecc=3.97, L=(3, 5)[i // 5], mass=10.**(i % 5))
    elif m := re.fullmatch(r'F(\d+)', k):
        i = int(m[1]); o, d, g = pose(4, i); o = o - .5
        if i < 9: gap = (.3, .1, .03)[i % 3]; c.update(off=o, d=d, a=7 - gap, ecc=gap * (.02, .5, .9)[i // 3], L=(0, 1, 1)[i % 3])      # a shell: film all round, 22 cells from pole to pole
        else: c.update(off=o, d=d, ecc=4 - (.003, .001, .0003)[(i - 9) % 3], L=(5, 6)[(i - 9) // 3])                             # two spheres, a narrower gap
    elif m := re.fullmatch(r'Y(\d+)L(\d)', k):                              # a shell: a film of Y/1000 cells all round
        i = int(m[1]) / 1e3; c.update(off=np.array([.13, -.21, .34]), d=np.array([.48, .6, .64]), a=7 - i, ecc=.3 * i, L=int(m[2]))
    elif m := re.fullmatch(r'V(\d+)L(\d)', k):                              # a flat wall V/1000 of a cell off a lattice plane, on the wet side
        c.update(scene='flat:.1:%s:A:L%s:s0.3700,0.2300' % (repr(int(m[1]) / 1e3), m[2]), off=np.zeros(3), d=np.array([0., 0, 1.]), ecc=3.9, L=int(m[2]), depth=int(m[1]) / 1e3)
    elif m := re.fullmatch(r'T(\d+)L(\d)([FN])', k): c.update(throat='t%sL%s' % (m[1], m[2]), forced=m[3] == 'F', off=np.zeros(3), d=np.array([1., 0, 0]), ecc=3.9, L=int(m[2]))
    elif m := re.fullmatch(r'W(\d+)', k):                                   # a ball near a flat wall (W0 to W7) or a round one (W8 to W14) that lies this far off a lattice plane, on the wet side
        i = int(m[1]); wall, dl = ('flat', i + 2) if i < 8 else ('tube', (2, 3, 4, 5, 6, 7, 9)[i - 8]); g = rng(5, i); u = .05 + .9 * g.random(2); c.update(scene='%s:.1:1e-%d:A:L2:s%.4f,%.4f' % (wall, dl, *u), off=np.zeros(3), d=np.array([0., 0, 1.]), ecc=3.9, L=2, depth=10.**-dl)
    else:
        try: q = acases.case(k)
        except Exception: q = gcase.case(k)
        c.update(off=np.array(q['off'], float), d=np.array(q['d'], float), ecc=float(q['ecc']), L=q['L'], h=float(q.get('h', 1.)), hw=q.get('hw'), nest=q.get('nest'))
    if c['nest'] is None: c['nest'] = c['off'] + (c['ecc'] + c['a'] + (c['b'] - c['a'] - c['ecc']) / 2) * c['d']
    c['hw'] = list(c['hw'] or [3 * c['h'] / 2**j for j in range(1, c['L'] + 1)]); c['gap'] = float(c['b'] - c['a'] - c['ecc']); c['room'] = inside(c['off'], c['d'], c['ecc'])
    return c
if __name__ == '__main__':
    import sys
    for k in sys.argv[1:]: c = case(k); print(k, {q: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for q, v in c.items()})
