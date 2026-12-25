"""Reference by point forces. python mfs.py SEED N F OUT [r len gaps...] | python mfs.py ball F OUT (closed series, ball in a ball).
Point forces inside every body and outside the cavity, strengths by least squares on the walls, checked at other wall points.
F scales every spacing. Resistance columns: three forces and three torques of each body, motions as in the solver."""
import json, sys, time
import numpy as np
import scipy.linalg as sl
from parts import Ellipsoid, Body
from place3 import seg, onto

CG, DEP, REG, ONLY = 0.35, 2.5, 1e-13, False                                               # spacing over the local gap; depth over the spacing


def cloud(p, rng, n):
    """random points on the surface, uniform by area."""
    a, b, r = seg(p)
    L = np.linalg.norm(b - a)
    v = rng.standard_normal((n, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    if L == 0:
        return a + r * v, v
    t = (b - a) / L
    cyl = rng.random(n) < L / (L + 2 * r)
    w = v - np.outer(v @ t, t)
    w /= np.linalg.norm(w, axis=1)[:, None]
    X = np.where(cyl[:, None], a + rng.random(n)[:, None] * (b - a) + r * w, np.where((v @ t > 0)[:, None], b, a) + r * v)
    return X, np.where(cyl[:, None], w, v)


def gapball(i, Y, N, S, cav):
    """radius of the largest ball in the fluid touching the wall i at Y (outward N into the fluid) and another wall."""
    u, v = np.zeros(len(Y)), np.full(len(Y), 2 * cav.r[0])
    for _ in range(40):
        m = 0.5 * (u + v)
        d = np.full(len(Y), np.inf)
        for k in range(len(S)):
            if k != i:
                q = S[k].dist(Y + m[:, None] * N)[0]
                d = np.minimum(d, -q if S[k] is cav else q)
        ok = d >= m
        u, v = np.where(ok, m, u), np.where(ok, v, m)
    return u


def spread(X, s):
    """thin a cloud to spacing s(x): keep a point if no kept point is nearer than its spacing (small spacings first)."""
    o = np.argsort(s, kind='stable')
    K = np.empty((len(X), 3))
    keep, n = [], 0
    for i in o:
        if n == 0 or ((K[:n] - X[i])**2).sum(1).min() > s[i]**2:
            K[n] = X[i]
            n += 1
            keep.append(i)
    return np.array(keep)


def points(S, cav, f, rng, dens):
    """per wall: points, normals into the fluid, spacing."""
    out = []
    for i, p in enumerate(S):
        r = seg(p)[2]
        rod = (seg(p)[0] != seg(p)[1]).any()
        s0 = (0.12 * r if p is cav else 0.5 * r if rod else 0.25 * r) * f
        parts = []
        X, N = cloud(p, rng, 4000 if not rod else 6000)
        parts.append((X, N))
        # more candidates near every narrow place
        from place3 import closest
        for j, q in enumerate(S):
            if j == i:
                continue
            if p is cav or q is cav:
                u = q if p is cav else p
                x = max(seg(u)[:2], key=lambda z: np.linalg.norm(z - cav.c))
                gap = cav.r[0] - np.linalg.norm(x - cav.c) - seg(u)[2]
                y = onto(p, (x + (x - cav.c))[None])[0][0]
            else:
                a, b = closest(p, q)
                gap = np.linalg.norm(a - b) - r - seg(q)[2]
                y = onto(p, b[None])[0][0]
            for w in 2.0**np.arange(0, 9):
                Y, M = onto(p, y + w * gap * rng.standard_normal((1500, 3)))
                if w * gap < (3 if p is not cav else 0.4) * r:
                    parts.append((Y, M))
        X, N = (np.concatenate(z) for z in zip(*parts))
        if p is cav:
            N = -N
        s = np.minimum(s0, CG * f * gapball(i, X, N, S, cav) * 2)
        k = spread(X, s / dens)
        out.append((X[k], N[k], s[k]))
    return out


def stokeslet(X, Y):
    d = X[:, None] - Y[None]
    r = np.sqrt((d**2).sum(-1))
    G = d[:, :, :, None] * d[:, :, None, :] / r[:, :, None, None]**3
    for c in range(3):
        G[:, :, c, c] += 1 / r
    return G.transpose(0, 2, 1, 3).reshape(3 * len(X), 3 * len(Y)) / (8 * np.pi)


def motion(X, b):
    r = (X - b.centre) / b.length
    o = np.zeros((len(X), 3, 6))
    for t in range(3):
        o[:, t, t] = 1
    o[:, 1, 3], o[:, 2, 3] = -r[:, 2], r[:, 1]
    o[:, 2, 4], o[:, 0, 4] = -r[:, 0], r[:, 2]
    o[:, 0, 5], o[:, 1, 5] = -r[:, 1], r[:, 0]
    return o


def solve(bodies, cav, f, seed=0):
    rng = np.random.default_rng(seed)
    S = [b.parts[0] for b in bodies] + [cav]
    src = points(S, cav, f, rng, 1.0)
    if ONLY:
        print([len(q[0]) for q in src])
        raise SystemExit
    col = points(S, cav, f, rng, 1.6)
    chk = points(S, cav, f, rng, 1.0)
    Y = []
    for p, (X, N, s) in zip(S, src):
        r = seg(p)[2]
        dmax = 0.8 * r if p is cav else 0.75 * r if (seg(p)[0] != seg(p)[1]).any() else 0.6 * r
        Y.append(X - np.minimum(DEP * s, dmax)[:, None] * N)
    Ya = np.concatenate(Y)
    nt = 6 * len(bodies)

    def rhs(q):
        out = []
        for i, (X, _, _) in enumerate(q):
            V = np.zeros((len(X), 3, nt))
            if i < len(bodies):
                V[:, :, 6 * i:6 * i + 6] = motion(X, bodies[i])
            out.append(V)
        return np.concatenate(out).reshape(-1, nt)
    Xc, wt = np.concatenate([q[0] for q in col]), np.concatenate([q[2] for q in col])
    A = np.empty((3 * len(Xc), 3 * len(Ya)), order='F')
    for i in range(0, len(Ya), 200):
        A[:, 3 * i:3 * i + 600] = stokeslet(Xc, Ya[i:i + 200])
    b = rhs(col)
    sc = 1 / np.linalg.norm(A, axis=0)
    w = np.repeat(np.maximum(wt, 1e-3 * wt.max()), 3)[:, None]**0.5
    A *= w
    A *= sc
    bQ, R = sl.qr_multiply(A, np.asfortranarray((w * b).T), mode='right', overwrite_a=True)
    del A
    n0 = len(R)
    Q2, R2 = sl.qr(np.concatenate([R, REG * np.eye(n0)]), mode='economic', overwrite_a=True, check_finite=False)
    F = sc[:, None] * sl.solve_triangular(R2, Q2[:n0].T @ bQ.T)
    Xk = np.concatenate([q[0] for q in chk])
    e = np.concatenate([stokeslet(Xk[i:i + 200], Ya) @ F for i in range(0, len(Xk), 200)]) - rhs(chk)
    D = np.zeros((nt, nt))
    n = 0
    F3 = F.reshape(-1, 3, nt)
    for i, b in enumerate(bodies):
        m = len(Y[i])
        D[6 * i:6 * i + 6] = np.einsum('nct,ncq->tq', motion(Y[i], b), F3[n:n + m])
        n += m
    return D, dict(sources=[len(y) for y in Y], points=len(Xc), residual_max=float(np.abs(e).max()), residual_rms=float(np.sqrt((e**2).mean())), asym=float(np.linalg.norm(D - D.T) / np.linalg.norm(D)),
                   largest=float(np.abs(F).max()), by_wall=[float(np.abs(e[3 * i:3 * j]).max()) for i, j in zip(np.cumsum([0] + [len(q[0]) for q in chk])[:-1], np.cumsum([len(q[0]) for q in chk]))], worst_at=np.concatenate([q[0] for q in chk])[np.argsort(-np.abs(e).reshape(-1, 3 * nt).max(1))[:8]].tolist())


if __name__ == '__main__':
    t0 = time.time()
    a = sys.argv[1:]
    if a[0] == 'ball':
        exact = {0.5: 68.23009144796708, 2.5: 86.26880706381907, 4.0: 255.51214521129316, 4.3: 918.2145937494164}      # closed series, refs.f_exact(e, 1.6, 6)
        off, d = np.array([.3, .2, .4]), np.array([.36, .48, .8])
        rec = []
        for e in exact:
            D, i = solve([Body([Ellipsoid(off + e * d, 1.6)], length=1.6)], Ellipsoid(off, 6.0), float(a[1]))
            i.update(e=e, error=float(d @ D[:3, :3] @ d / exact[e] - 1))
            print(i, flush=True)
            rec.append(i)
        json.dump(rec, open(a[2], 'w'))
    else:
        from scenes import scene
        kw = {}
        if len(a) > 4:
            kw = dict(r=float(a[4]), length=float(a[5]))
        if len(a) > 6:
            kw['gaps'] = tuple(([float(g) for g in a[6:]] * 6)[:6])
        bodies, cav = scene(int(a[0]), int(a[1]), **kw)
        import os
        rs = int(os.environ.get('RS', 0))                                       # seed of the clouds
        CG = float(os.environ.get('CG', CG))
        D, i = solve(bodies, cav, float(a[2]), rs)
        i.update(R=D.tolist(), f=float(a[2]), rs=rs, cg=CG, seconds=time.time() - t0)
        json.dump(i, open(a[3], 'w'))
        print({k: v for k, v in i.items() if k != 'R'}, np.diag(D)[:3])
