"""mac.py N scene gap axis ...: resting slow flow round a level box in the closed room of 8, staggered differences on N^3 equal cells, body moving along x (0) or z (2) with unit speed; drag by the work of the walls, half the integral of the squared speed. Body's faces must lie on grid planes.
Pressure by conjugate directions on the Schur complement; each velocity by conjugate directions with the empty room's exact inverse (sine transforms)."""
import sys, json, time, numpy as np
from scipy.fft import dstn, idstn
N, scene, gap, ax = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); h = 8 / N; half = dict(cube=(.5, .5, .5), plate=(1., 1., .25))[scene]; t0 = time.time()
a = np.array([3.5 - half[0], 3.5 - half[1], gap]); b = a + 2 * np.array(half); I0, I1 = np.rint(a / h).astype(int), np.rint(b / h).astype(int); assert np.allclose(I0 * h, a) and np.allclose(I1 * h, b); T = {}
def make(c):
    """nodes of component c: N-1 along c (on planes), N across; body nodes (closed along c, half cells across)"""
    sh = [N - 1 if d == c else N for d in range(3)]; g = np.meshgrid(*[np.arange(n) + (1 if d == c else .5) for d, n in enumerate(sh)], indexing='ij'); B = np.ones(sh, bool)
    for d in range(3): B &= (g[d] >= I0[d] - 1e-9) & (g[d] <= I1[d] + 1e-9)
    lam = 0
    for d, n in enumerate(sh): k = np.arange(1, n + 1); lam = lam + (4 / h**2 * np.sin(np.pi * k / (2 * N)) ** 2).reshape([-1 if e == d else 1 for e in range(3)])
    dg = np.zeros(sh); w = np.zeros(sh)                                                       # diagonal and the wall's share when the body has speed 1
    for d in range(3):
        for s in (1, -1):
            nb = np.zeros(sh, bool); q = [slice(None)] * 3; r = [slice(None)] * 3; q[d], r[d] = (slice(0, -1), slice(1, None)) if s == 1 else (slice(1, None), slice(0, -1)); nb[tuple(q)] = B[tuple(r)]; e = [slice(None)] * 3; e[d] = -1 if s == 1 else 0; wall = np.zeros(sh, bool); wall[tuple(e)] = True; f = 1 if d == c else 2
            dg += np.where(nb | wall, f, 1.); w += np.where(nb, f, 0.)
    return dict(c=c, B=B, F=~B, lam=lam, dg=dg / h**2, w=w / h**2 * ~B, types=[1 if d == c else 2 for d in range(3)])
for c in range(3): T[c] = make(c)
def lap(t, u):
    """- Laplacian on fluid nodes, zero body and walls"""
    r = t['dg'] * u
    for d in range(3): q, z = [slice(None)] * 3, [slice(None)] * 3; q[d], z[d] = slice(0, -1), slice(1, None); q, z = tuple(q), tuple(z); r[q] -= u[z] / h**2; r[z] -= u[q] / h**2
    return r * t['F']
def pre(t, r):
    for d in range(3): r = dstn(r, type=t['types'][d], axes=[d], norm='ortho')
    r = r / t['lam']
    for d in range(3): r = idstn(r, type=t['types'][d], axes=[d], norm='ortho')
    return r * t['F']
def vel(t, f, tol=1e-9):
    x = np.zeros_like(f); r = f * t['F']; z = pre(t, r); p = z; rz = (r * z).sum(); r0 = rz; n = 0
    if rz == 0: return x
    while rz > tol**2 * r0 and n < 200: q = lap(t, p); al = rz / (p * q).sum(); x += al * p; r = r - al * q; z = pre(t, r); rn = (r * z).sum(); p = z + rn / rz * p; rz = rn; n += 1
    T['its'] = n; return x
C = np.ones((N,) * 3, bool); C[tuple(slice(I0[d], I1[d]) for d in range(3))] = False
def grad(p, c): q, z = [slice(None)] * 3, [slice(None)] * 3; q[c], z[c] = slice(0, -1), slice(1, None); return (p[tuple(z)] - p[tuple(q)]) / h * T[c]['F']
def div(u):
    r = np.zeros((N,) * 3)
    for c in range(3): q, z = [slice(None)] * 3, [slice(None)] * 3; q[c], z[c] = slice(0, -1), slice(1, None); r[tuple(q)] += u[c] / h; r[tuple(z)] -= u[c] / h
    return r * C
V = [T[c]['B'] * 1. * (c == ax) for c in range(3)]; u0 = [vel(T[c], T[c]['w'] * (c == ax)) for c in range(3)]; p = np.zeros((N,) * 3); r = -div([u + v for u, v in zip(u0, V)]); q = r.copy(); rr = (r * r).sum(); r0 = rr; n = 0; u = u0
while rr > 1e-14 * r0 and n < 150:                                                              # div A^-1 grad p = - div u0 with sign so that the operator is positive
    d = [vel(T[c], grad(q, c)) for c in range(3)]; Sq = div(d); Sq = -Sq; al = rr / (q * Sq).sum(); p += al * q; r = r - al * Sq; u = [x - al * y for x, y in zip(u, d)] if False else [x + (-al) * (-1) * y * -1 if False else x - al * y for x, y in zip(u, d)]; rn = (r * r).sum(); q = r + rn / rr * q; rr = rn; n += 1
    if n % 5 == 0: print(n, (rr / r0) ** .5, T['its'], round(time.time() - t0), flush=True)
U = [x + v for x, v in zip(u, V)]; K = sum((x[t['F']] ** 2).sum() for x, t in zip(u, [T[c] for c in range(3)])) * h**3 / 2; t = T[ax]
P = sum((u[c] * lap(T[c], u[c])).sum() for c in range(3)) * h**3 - 2 * (u[ax] * t['w']).sum() * h**3 + t['w'].sum() * h**3   # sum over links of squared differences / h^2
o = dict(N=N, scene=scene, gap=gap, axis=ax, drag=float(P), K=float(K), div=float(abs(div(U)).max()), steps=n, t=time.time() - t0); print(json.dumps(o)); json.dump(o, open('mac_%s_%g_%d_%d.json' % (scene, gap, ax, N), 'w'))
