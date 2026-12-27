"""macm.py n steps: second method for one marched scene. Staggered differences on equal cells 1/n in the room 8 x 6 x 6, box 2 x 1.6 x 1.2 whose faces lie on grid planes, moved along x by whole cells each step (so the lattice cut is the same at each step). Density 10, step .1 (density/step 100), centre from (2.4, 3, 2.9), start from the slow flow.
Pressure by conjugate directions; each speed by conjugate directions with the empty room's exact inverse."""
import sys, time, numpy as np
from scipy.fft import dstn, idstn, dctn, idctn
n, steps = int(sys.argv[1]), int(sys.argv[2]); h = 1 / n; Ns = (8 * n, 6 * n, 6 * n); rho, dt, V = 10., .1, 1.; half = np.array([1., .8, .6]); W = 4; t0 = time.time()
sha = lambda d, v: v.reshape([-1 if e == d else 1 for e in range(3)])
LN = sum(sha(d, 4 / h**2 * np.sin(np.pi * np.arange(m) / (2 * m)) ** 2) for d, m in enumerate(Ns)); LN[0, 0, 0] = 1.
LA = [sum(sha(d, 4 / h**2 * np.sin(np.pi * np.arange(1, m + (0 if d == c else 1)) / (2 * m)) ** 2) for d, m in enumerate(Ns)) for c in range(3)]


def sl(d, a, b): q = [slice(None)] * 3; q[d] = slice(a, b); return tuple(q)


class Pose:
    def __init__(s, cen, al):
        s.al = al; a, b = (cen - half) / h, (cen + half) / h; I0, I1 = np.rint(a).astype(int), np.rint(b).astype(int); assert abs(I0 - a).max() < 1e-6 and abs(I1 - b).max() < 1e-6; s.T = []; s.C = np.ones(Ns, bool); s.C[tuple(slice(i, j) for i, j in zip(I0, I1))] = False
        for c in range(3):
            sh = [m - 1 if d == c else m for d, m in enumerate(Ns)]; g = np.ogrid[tuple(slice(0, m) for m in sh)]; B = np.ones(sh, bool)
            for d in range(3): x = g[d] + (1 if d == c else .5); B &= (x >= I0[d] - 1e-9) & (x <= I1[d] + 1e-9)
            dg = np.zeros(sh); w = np.zeros(sh); lk = np.zeros(sh)
            for d in range(3):
                for k in (1, -1):
                    nb = np.zeros(sh, bool); q, r = (sl(d, 0, -1), sl(d, 1, None)) if k == 1 else (sl(d, 1, None), sl(d, 0, -1)); nb[q] = B[r]; wl = np.zeros(sh, bool); wl[sl(d, -1, None) if k == 1 else sl(d, 0, 1)] = True; f = 1 if d == c else 2; dg += np.where(nb | wl, f, 1.); w += np.where(nb, f, 0.)
            hm = np.zeros(sh)                                                                         # half cells of fluid at body nodes on the two faces across c
            if c == 0: hm[I0[0] - 1] = .5 * B[I0[0] - 1]; hm[I1[0] - 1] = .5 * B[I1[0] - 1]
            s.T.append(dict(B=B, F=~B, dg=dg / h**2, w=w / h**2 * ~B, ty=[1 if d == c else 2 for d in range(3)], lam=LA[c] + al, hm=hm))
    def lap(s, c, u):
        t = s.T[c]; r = (t['dg'] + s.al) * u
        for d in range(3): q, z = sl(d, 0, -1), sl(d, 1, None); r[q] -= u[z] / h**2; r[z] -= u[q] / h**2
        r *= t['F']; return r
    def pre(s, c, r):
        t = s.T[c]
        for d in range(3): r = dstn(r, type=t['ty'][d], axes=[d], norm='ortho', workers=W)
        r = r / t['lam']
        for d in range(3): r = idstn(r, type=t['ty'][d], axes=[d], norm='ortho', workers=W)
        return r * t['F']
    def vel(s, c, f, tol):
        x = np.zeros_like(f); r = f * s.T[c]['F']; z = s.pre(c, r); p = z; rz = (r * z).sum(); r0 = rz; k = 0
        if rz == 0: return x
        while rz > tol**2 * r0 and k < 200: q = s.lap(c, p); a = rz / (p * q).sum(); x += a * p; r = r - a * q; z = s.pre(c, r); rn = (r * z).sum(); p = z + rn / rz * p; rz = rn; k += 1
        s.its = k; return x
    def grad(s, p, c): return (p[sl(c, 1, None)] - p[sl(c, 0, -1)]) / h * s.T[c]['F']
    def div(s, u):
        r = np.zeros(Ns)
        for c in range(3): r[sl(c, 0, -1)] += u[c] / h; r[sl(c, 1, None)] -= u[c] / h
        return r * s.C
    def pp(s, r):
        if not s.al: return r
        q = dctn(r, type=2, norm='ortho', workers=W); q[0, 0, 0] = 0; return r + s.al * idctn(q / LN, type=2, norm='ortho', workers=W) * s.C
    def solve(s, uo, p, tol=1e-7):
        T = s.T; Vb = [T[c]['B'] * V * (c == 0) for c in range(3)]; f = [s.al * uo[c] * T[c]['F'] + (T[c]['w'] * V if c == 0 else 0) for c in range(3)]; it = 1e-9; u = [s.vel(c, f[c] - s.grad(p, c), it) for c in range(3)]; r = -s.div([a + b for a, b in zip(u, Vb)]); m = s.C.sum(); r -= r.sum() / m * s.C; z = s.pp(r); q = z; rz = (r * z).sum(); ref = None; k = 0
        b = s.div(Vb); ref = (b * s.pp(b)).sum()
        while rz > tol**2 * ref and k < 150: d = [s.vel(c, s.grad(q, c), it) for c in range(3)]; Sq = -s.div(d); a = rz / (q * Sq).sum(); p = p + a * q; u = [x - a * y for x, y in zip(u, d)]; r = r - a * Sq; z = s.pp(r); rn = (r * z).sum(); q = z + rn / rz * q; rz = rn; k += 1
        U = [a + b for a, b in zip(u, Vb)]; t = T[0]; g = (p[1:] - p[:-1]) / h                               # force: what the body's nodes get from their fluid neighbours
        visc = (t['w'] * (V - u[0])).sum(); P = np.zeros_like(t['w']); pc = p * s.C; P = (pc[1:] - pc[:-1]) / h * t['B']; F = (visc + P.sum() + s.al * (t['hm'] * (V - uo[0])).sum()) * h**3; s.k = k
        K = rho / 2 * h**3 * (sum((U[c][T[c]['F']] ** 2).sum() for c in range(3)) + (t['hm']).sum() * V * V); return U, p, F, K


cen = np.array([2.4, 3., 2.9]); S = Pose(cen, 0.); z = [np.zeros([m - 1 if d == c else m for d, m in enumerate(Ns)]) for c in range(3)]; U, p, F, K = S.solve(z, np.zeros(Ns)); print('start', F, K, S.k, S.its, round(time.time() - t0), flush=True); o = [(0, F, K)]; p = np.zeros(Ns)
for i in range(1, steps + 1): S = Pose(cen + [i * dt * V, 0, 0], rho / dt); U, p, F, K = S.solve(U, p); o.append((i, F, K)); print(i, F, K, S.k, S.its, round(time.time() - t0), flush=True); np.savetxt('macm_%d.txt' % n, np.array(o))
