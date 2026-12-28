"""tmac2.py SCENE kx n [steps] [out.npz]: tmac.py for several boxes with one common turn, each carried along the same axis of the turned frame, each by a whole number of cells a step (kx cells a step for the fastest).
Force and torque are given for each body; keys as in tmac.py with one more index (body)."""
import sys, time, numpy as np
from scipy.linalg import eigh
from scenes2 import *


def lines(lo, hi, faces, first, big, r, wall):
    """grid lines on [lo, hi]: cells grow from every face (and from the ends: first cell 'wall') by the factor r up to big"""
    f = [lo] + sorted(faces) + [hi]; o = [lo]
    for a, b in zip(f[:-1], f[1:]):
        x = np.linspace(a, b, 4001); d0 = max(first, wall) if a == lo else first; d1 = max(first, wall) if b == hi else first; s = np.minimum(np.minimum(d0 + (r - 1) * (x - a), d1 + (r - 1) * (b - x)), big); q = np.r_[0, np.cumsum((1 / s[1:] + 1 / s[:-1]) / 2 * np.diff(x))]; m = max(2, int(np.ceil(q[-1]))); o += list(np.interp(np.linspace(0, q[-1], m + 1)[1:], q, x))
    return np.array(o)


def travel(lo, hi, a, b, h, r, big):
    """equal cells h over [a, b] (b - a a whole number of h), growing outside"""
    o = list(a + h * np.arange(int(round((b - a) / h)) + 1))
    for end, sg in ((hi, 1), (lo, -1)):
        x = o[-1] if sg > 0 else o[0]; d = h; q = []
        while (end - x) * sg > 1e-9: d = min(d * r, big); x += sg * d; q.append(x)
        x0 = o[-1] if sg > 0 else o[0]
        if q: k = (end - x0) / (q[-1] - x0); q = [x0 + (z - x0) * k for z in q]
        o = o + q if sg > 0 else q[::-1] + o
    return np.array(o)


sl = lambda d, a, b: tuple(slice(a, b) if e == d else slice(None) for e in range(3))
sha = lambda d, v: v.reshape([-1 if e == d else 1 for e in range(3)])


def oned(X):
    """for nodes on the lines (inner ones) and nodes at the cells' centres: mass, links (m+1: to the wall, between, to the wall), eigenvectors"""
    dx = np.diff(X); o = {}
    for k, m, g in (('n', (dx[1:] + dx[:-1]) / 2, 1 / dx), ('c', dx, 1 / np.r_[dx[0] / 2, (dx[1:] + dx[:-1]) / 2, dx[-1] / 2])):
        K = np.diag(g[1:] + g[:-1]) - np.diag(g[1:-1], 1) - np.diag(g[1:-1], -1); w, V = eigh(K, np.diag(m)); o[k] = (m, g, w, V)
    g = np.r_[0, o['c'][1][1:-1], 0]; K = np.diag(g[1:] + g[:-1]) - np.diag(g[1:-1], 1) - np.diag(g[1:-1], -1); w, V = eigh(K, np.diag(dx)); w[0] = 0; o['p'] = (dx, g, w, V); return o


def tens(V, r, t):
    n0, n1, n2 = r.shape; A = [v.T if t else v for v in V]; r = (A[0] @ r.reshape(n0, -1)).reshape(-1, n1, n2); r = np.matmul(A[1], r); return r @ A[2].T


class Grid:
    def __init__(s, sc, kx, n):
        s.sc = sc; ps = poses(sc, 0.); s.nb = len(ps); s.c0, s.Q = ps[0]; e = np.array([p['d'] for p in sc['paths']]) @ s.Q; s.ax = int(np.abs(e).max(0).argmax()); assert np.abs(np.delete(e, s.ax, 1)).max() < 1e-9, 'path not along a body axis'
        s.r = np.array([(c - s.c0) @ s.Q for c, _ in ps]); s.nar = nar(sc, s.r)
        s.sp = e[:, s.ax]; s.half = np.array([b['half'] for b in sc['bodies']]); lo, hi = np.array(sc['room']['lo']), np.array(sc['room']['hi']); co = np.array([[(lo, hi)[(i >> k) & 1][k] for k in range(3)] for i in range(8)]); y = (co - s.c0) @ s.Q; L, H = y.min(0), y.max(0); s.lo, s.hi = lo, hi; s.al = sc['rho'] / sc['dt']; s.level = np.abs(np.abs(s.Q).max(0) - 1).max() < 1e-12
        s.h = np.abs(s.sp).max() * sc['dt'] / kx; first = min(.6 / n, .5 / np.sqrt(s.al) * 16 / n, 3 * s.nar / n); s.X = []
        for k in range(3):
            if k != s.ax: s.X.append(lines(L[k], H[k], sorted(set(np.round(np.r_[s.r[:, k] - s.half[:, k], s.r[:, k] + s.half[:, k]], 10))), first, 4.8 / n, 1 + 3.2 / n, 1.8 / n))
            else: T = s.sp * sc['dt'] * sc['steps']; m = 3 * kx; q = np.concatenate([s.r[:, k] + g * s.half[:, k] + f * T for g in (-1, 1) for f in (0, 1)]); a, b = q.min(), q.max(); j = (q - a) / s.h; assert np.abs(j - np.rint(j)).max() < 1e-6, 'faces not on lines'; s.X.append(travel(L[k], H[k], a - m * s.h, b + m * s.h, s.h, 1 + 3.2 / n, 4.8 / n))
        s.D = [oned(x) for x in s.X]; s.N = tuple(len(x) - 1 for x in s.X); s.cc = [(x[1:] + x[:-1]) / 2 for x in s.X]; s.dx = [np.diff(x) for x in s.X]
        s.pos = [[(s.X[d][1:-1] if d == c else s.cc[d]) for d in range(3)] for c in range(3)]; s.vc = np.einsum('i,j,k->ijk', *s.dx); s.LP = sum(sha(d, s.D[d]['p'][2]) for d in range(3)); s.LP.flat[0] = 1.; s.VP = [s.D[d]['p'][3] for d in range(3)]
        g = s.c0 + np.stack(np.meshgrid(*s.cc, indexing='ij'), -1) @ s.Q.T; wet = ((g > lo) & (g < hi)).all(-1); s.wet = np.ones(s.N, bool) if s.level else wet; s.room = []; s.m = []
        for c in range(3):
            q = np.ones(s.N, bool) if s.level else wet; s.room.append(q[sl(c, 1, None)] & q[sl(c, 0, -1)]); s.m.append(np.einsum('i,j,k->ijk', *[s.D[d]['n' if d == c else 'c'][0] for d in range(3)]))
        s.LA = [sum(sha(d, s.D[d]['n' if d == c else 'c'][2]) for d in range(3)) for c in range(3)]; s.VA = [[s.D[d]['n' if d == c else 'c'][3] for d in range(3)] for c in range(3)]
        s.ar = [np.einsum('i,j,k->ijk', *[np.ones(s.N[d] - 1) if d == c else s.dx[d] for d in range(3)]) for c in range(3)]


class Step:
    def __init__(s, G, t, al):
        s.G, s.al = G, al; ax = G.ax; s.o = G.r.copy(); s.o[:, ax] += G.sp * t; s.C = G.wet.copy(); s.T = []; ins = lambda X, j, e: np.ix_(*[np.abs(X[d] - s.o[j, d]) < G.half[j, d] + e for d in range(3)])
        for j in range(G.nb): s.C[ins(G.cc, j, 0)] = False
        for c in range(3):
            sh0 = [len(q) for q in G.pos[c]]; Bs = [np.zeros(sh0, bool) for _ in range(G.nb)]
            for j in range(G.nb): Bs[j][ins(G.pos[c], j, 1e-9)] = True
            B = np.any(Bs, 0); F = G.room[c] & ~B; ar = G.m[c]; cond = []; ws = [np.zeros(sh0) for _ in Bs]
            for d in range(3):                                                                          # links along d: array with one more entry than nodes
                m, g = G.D[d]['n' if d == c else 'c'][:2]; A = ar / sha(d, m); sh = list(B.shape); sh[d] += 1; k = np.empty(sh); gg = sha(d, g); k[sl(d, 0, -1)] = A * gg[sl(d, 0, -1)]; k[sl(d, -1, None)] = A[sl(d, -1, None)] * gg[sl(d, -1, None)]
                if d != c:                                                                              # wall of the body halfway: the link is from the fluid cell's centre to its face
                    a, b = ~F[sl(d, 0, -1)], ~F[sl(d, 1, None)]; j = np.nonzero(a != b); i = j[d]; fl = np.where(a[j], i + 1, i); aa = A[tuple(np.where(a[j], i + 1, i) if e == d else j[e] for e in range(3))]; jj = tuple(i + 1 if e == d else j[e] for e in range(3)); k[jj] = aa / (m[fl] / 2)
                cond.append(k); ki = k[sl(d, 1, -1)]
                for B1, w in zip(Bs, ws): w[sl(d, 0, -1)] += ki * B1[sl(d, 1, None)]; w[sl(d, 1, None)] += ki * B1[sl(d, 0, -1)]
            dg = sum(k[sl(d, 0, -1)] + k[sl(d, 1, None)] for d, k in enumerate(cond)); hs = []
            for j, B1 in enumerate(Bs):
                hm = np.zeros(B.shape)
                if c == ax:
                    x = G.pos[c][c]; dx = G.dx[c]; i = np.flatnonzero(np.abs(np.abs(x - s.o[j, ax]) - G.half[j, ax]) < 1e-9); assert len(i) == 2
                    for q, width in ((i[0], dx[i[0]]), (i[1], dx[i[1] + 1])): z = sl(c, q, q + 1); hm[z] = B1[z] * G.ar[c][z] * width / 2
                hs.append(hm)
            s.T.append(dict(Bs=Bs, F=F, cond=cond, dg=dg + al * ar, ws=[w * F for w in ws], hs=hs))
        s.V = G.sp
    def lap(s, c, u):
        t = s.T[c]; r = t['dg'] * u
        for d in range(3): k = t['cond'][d][sl(d, 1, -1)]; r[sl(d, 0, -1)] -= k * u[sl(d, 1, None)]; r[sl(d, 1, None)] -= k * u[sl(d, 0, -1)]
        r *= t['F']; return r
    def pre(s, c, r): G = s.G; return tens(G.VA[c], tens(G.VA[c], r, True) / (G.LA[c] + s.al), False) * s.T[c]['F']
    def vel(s, c, f, tol):
        x = np.zeros_like(f); r = f * s.T[c]['F']; z = s.pre(c, r); p = z; rz = (r * z).sum(); r0 = rz; k = 0
        if rz <= 0: return x
        while rz > tol**2 * r0 and k < 300: q = s.lap(c, p); a = rz / (p * q).sum(); x += a * p; r -= a * q; z = s.pre(c, r); rn = (r * z).sum(); p = z + rn / rz * p; rz = rn; k += 1
        s.its = max(s.its, k); return x
    def grad(s, p, c): return (p[sl(c, 1, None)] - p[sl(c, 0, -1)]) * s.G.ar[c]
    def div(s, u):
        r = np.zeros(s.G.N)
        for c in range(3): f = u[c] * s.G.ar[c]; r[sl(c, 0, -1)] += f; r[sl(c, 1, None)] -= f
        return r * s.C
    def pp(s, r):
        z = r / s.G.vc
        if s.al: q = tens(s.G.VP, r, True) / s.G.LP; q[0, 0, 0] = 0; z = z + s.al * tens(s.G.VP, q, False)
        return z * s.C
    def solve(s, uo, p, tol=1e-7, u=None, m=None):
        """speeds and pressure together: residuals made smallest over all earlier directions; helper: empty room for the speeds, two inverse Laplacians for the pressure"""
        G, T, ax, V = s.G, s.T, s.G.ax, s.V; m = m or min(70, int(4.5e9 / (32 * np.prod(G.N)))); Vb = [sum(b * v for b, v in zip(T[c]['Bs'], V)) * (c == ax) for c in range(3)]; f = [(s.al * uo[c] * G.m[c] + (sum(w * v for w, v in zip(T[c]['ws'], V)) if c == ax else 0)) * T[c]['F'] for c in range(3)]; b = -s.div(Vb); wt = s.C * G.vc; wt = wt / wt.sum(); u = [np.zeros_like(x) for x in f] if u is None else [x * T[c]['F'] for c, x in enumerate(u)]
        sc = [1 / np.sqrt(T[c]['dg']) for c in range(3)] + [np.sqrt((1 + .1 * s.al) / G.vc)]; sh = [x.shape for x in sc]; cut = np.cumsum([0] + [x.size for x in sc]); vec = lambda z: np.concatenate([(x * y).ravel() for x, y in zip(z, sc)]); un = lambda v: [v[cut[i]:cut[i + 1]].reshape(sh[i]) / sc[i] for i in range(4)]
        op = lambda x: [s.lap(c, x[c]) + s.grad(x[3], c) * T[c]['F'] for c in range(3)] + [s.div(x[:3])]
        def hlp(r): d = r[3] - r[3].sum() * wt; q = s.pp(d); return [s.pre(c, r[c] - s.grad(q, c) * T[c]['F']) for c in range(3)] + [q]
        x = list(u) + [p]; ref = np.sqrt((vec(f + [b]) ** 2).sum()); k = 0
        while True:
            r = vec([y - z for y, z in zip(f + [b], op(x))]); be = np.sqrt(r @ r)
            if be <= tol * ref or k > 1500: break
            Q = [(r / be).astype(np.float32)]; Z = []; H = np.zeros((m + 1, m)); g = None
            for j in range(m):
                z = hlp(un(Q[j].astype(float))); Z.append([a.astype(np.float32) for a in z]); w = vec(op([a.astype(float) for a in Z[-1]]))
                for _ in range(2):
                    for i in range(j + 1): h = float(Q[i] @ w.astype(np.float32)); H[i, j] += h; w -= h * Q[i]
                H[j + 1, j] = np.sqrt(w @ w); Q.append((w / H[j + 1, j]).astype(np.float32)); k += 1; e1 = np.zeros(j + 2); e1[0] = be; y, *_ = np.linalg.lstsq(H[:j + 2, :j + 1], e1, rcond=None); g = np.linalg.norm(H[:j + 2, :j + 1] @ y - e1)
                if g <= tol * ref: break
            for i, a in enumerate(y): x = [q + a * z for q, z in zip(x, Z[i])]
        u, p = x[:3], x[3]; s.its = 0
        s.k = k; U = [a + b for a, b in zip(u, Vb)]; F = np.zeros((G.nb, 3)); Tq = np.zeros((G.nb, 3)); pc = p * s.C; rho = G.sc['rho']; K = np.zeros(3); D = 0.
        for c in range(3):
            t = T[c]; gp = s.grad(pc, c)
            for j in range(G.nb):
                vb = V[j] if c == ax else 0.; f = gp * t['Bs'][j] + s.al * t['hs'][j] * (U[c] - uo[c]) + t['ws'][j] * (vb - u[c]); F[j, c] = f.sum()
                for e in range(3):                                                                      # moments: friction on the sides acts at the face
                    if e != c: y = G.pos[c][e] - s.o[j, e]; yf = np.where(np.abs(y) > G.half[j, e], np.sign(y) * G.half[j, e], y); a_ = 3 - e - c; sg = 1 if (e, c) in ((0, 1), (1, 2), (2, 0)) else -1; Tq[j, a_] += sg * (f * sha(e, yf)).sum()
            w = G.m[c] * t['F'] + sum(t['hs']); K += [rho / 2 * (w * v * v).sum() for v in (U[c], uo[c], U[c] - uo[c])]
            for d in range(3): k_ = t['cond'][d]; x = U[c]; D += (k_[sl(d, 1, -1)] * (x[sl(d, 1, None)] - x[sl(d, 0, -1)]) ** 2).sum() + (k_[sl(d, 0, 1)] * x[sl(d, 0, 1)] ** 2).sum() + (k_[sl(d, -1, None)] * x[sl(d, -1, None)] ** 2).sum()
        s.Tq = Tq @ G.Q.T; return U, p, F @ G.Q.T, K, D


def nar(sc, r):
    """narrowest gap across the direction of motion between boxes (4.8 if none): sets the first cell"""
    if len(r) < 2: return 4.8
    h = np.array([b['half'] for b in sc['bodies']]); g = np.abs(r[0] - r[1]) - h[0] - h[1]; ax = int(np.abs(np.array(sc['paths'][0]['d']) @ poses(sc, 0.)[0][1]).argmax()); g = np.delete(g, ax); g = g[g > 0]; return g.min() if len(g) else 4.8


def probe(G, S, U, P, t):
    from scipy.interpolate import RegularGridInterpolator as I
    y = (P - G.c0) @ G.Q; v = np.stack([I((G.pos[c][0], G.pos[c][1], G.pos[c][2]), U[c], bounds_error=False, fill_value=None)(y) for c in range(3)], 1) @ G.Q.T
    for (c, Q), h in zip(poses(G.sc, t), G.half): v[(np.abs((P - c) @ Q) < h).all(1)] = np.nan
    return v


if __name__ == '__main__':
    a = sys.argv; TOL = float(a[6]) if len(a) > 6 else 1e-6; sc = scene2(a[1]); one = len(a) > 7                 # one: second body left out (control)
    if one: sc['bodies'], sc['paths'] = sc['bodies'][:1], sc['paths'][:1]
    kx, n = int(a[2]), int(a[3]); steps = int(a[4]) if len(a) > 4 else sc['steps']; out = a[5] if len(a) > 5 else None; t0 = time.time(); G = Grid(sc, kx, n); print('cells', G.N, np.prod(G.N), 'h', G.h, 'first', [round(float(x.min()), 4) for x in G.dx], flush=True); P = probes2(sc); VV = np.array([p['d'] for p in sc['paths']])
    z = [np.zeros(m.shape) for m in G.m]; S = Step(G, 0., 0.); v = G.sp
    if G.nb == 2:                                                                                        # each body alone in motion: symmetry of the resting matrix
        m = np.zeros((2, 2))
        for j in (0, 1): S.V = np.eye(2)[j]; m[:, j] = (S.solve(z, np.zeros(G.N), 1e-6)[2] @ G.Q)[:, G.ax]
        print('rest matrix', m.round(4).tolist(), 'unsymmetric %.1e' % (abs(m[0, 1] - m[1, 0]) / np.sqrt(m[0, 0] * m[1, 1])), flush=True); S.V = v
    U, p, F, K, D = S.solve(z, np.zeros(G.N), max(TOL, 1e-6)); w = (F * VV).sum(); print('start', F.round(4).tolist(), S.Tq.round(4).tolist(), K[0], S.k, 'bal %.1e' % ((w - D) / D), round(time.time() - t0), flush=True); R = {k: [] for k in 't F T K Kold Kdiff D u iters sec'.split()}; R0 = dict(F0=F, T0=S.Tq, K0=K[0]); p = np.zeros(G.N)
    for i in range(1, steps + 1):
        t1 = time.time(); S = Step(G, i * sc['dt'], G.al); U, p, F, K, D = S.solve(U, p, TOL, u=U); w = (F * VV).sum(); print(i, 'F', F.round(3).tolist(), 'T', S.Tq.round(3).tolist(), 'K', round(K[0], 5), S.k, 'bal %.1e' % ((w - (K[0] - K[1] + K[2]) / sc['dt'] - D) / max(abs(w), K[0] / sc['dt'])), round(time.time() - t1, 1), flush=True)
        for k, v in zip(R, (i * sc['dt'], F, S.Tq, *K, D, probe(G, S, U, P, i * sc['dt']), S.k, time.time() - t1)): R[k].append(v)
        if out: np.savez(out, **{k: np.array(v) for k, v in R.items()}, **R0, kx=kx, n=n, cells=np.prod(G.N))
    try: import resource; print('peak GB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    except Exception: pass
