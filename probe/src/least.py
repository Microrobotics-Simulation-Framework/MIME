"""Lanczos on the corrected cycle against the energy, on fields that meet the rows; full reorthogonalisation. Lowest Ritz pairs and what they look like."""
import os
import numpy as np
LIST = int(os.environ.get('LIST', 0))
DRAW = os.environ.get('DRAW')

nr = lambda x: np.linalg.norm(x, axis=0)


def shapes(Y, pts):
    """fluxes through the parts of flows curl(psi n) in a film round a ball: psi = harmonics of degree 1, 2, 3 (columns by degree)"""
    r, out = Y.rig, []
    F = []
    for i in range(3):
        F.append((1, lambda n, i=i: np.eye(3)[i] + 0 * n))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        F.append((2, lambda n, i=i, j=j: np.eye(3)[i] * n[:, j:j + 1] + np.eye(3)[j] * n[:, i:i + 1]))
    for i, j in ((0, 1), (1, 2)):
        F.append((2, lambda n, i=i, j=j: 2 * np.eye(3)[i] * n[:, i:i + 1] - 2 * np.eye(3)[j] * n[:, j:j + 1]))
    for c in ((3, 0, 0), (0, 3, 0), (0, 0, 3), (2, 1, 0), (2, 0, 1), (1, 2, 0), (0, 2, 1), (1, 0, 2), (0, 1, 2), (1, 1, 1)):
        F.append((3, lambda n, c=c: np.stack([c[a] * np.prod([n[:, b]**(c[b] - (a == b)) if c[b] - (a == b) > 0 or c[b] == 0 and a != b else np.ones(len(n)) for b in range(3)], 0) if c[a] else np.zeros(len(n)) for a in range(3)], 1)))
    return F


def run(S, Y, P, cyc, m, top=6, give=0):
    rng = np.random.default_rng(3)
    op = lambda r: P.back(cyc(r))
    g = S.Dty(S.Dx(P.back((rng.standard_normal(Y.n) / np.sqrt(Y.kd))[:, None])))
    v = P.rest(g)
    Z, KZ, MZ = [], [], []
    z = op(v)
    for k in range(m):                                                    # Lanczos for M K in the energy product: vectors z, images Dz
        d = S.Dx(z)
        for _ in range(2):
            for a, b in zip(Z, KZ):
                c = float((b * d).sum())
                d, z = d - c * b, z - c * a
        t = float(nr(d)[0])
        if t < 1e-13:
            break
        Z.append(z / t), KZ.append(d / t)
        z = op(P.rest(S.Dty(KZ[-1])))
        MZ.append(S.Dx(z))
    A = np.concatenate(KZ, 1)
    # Rayleigh matrix T = D z_i . D M K z_j : tridiagonal; formed whole for safety
    T = np.zeros((len(Z), len(Z)))
    for j in range(len(Z)):
        T[:, j] = (A.T @ MZ[j])[:, 0]
    T = 0.5 * (T + T.T)
    e, V = np.linalg.eigh(T)
    o = dict(low=e[:12].tolist(), high=e[-3:].tolist(), steps=len(Z), modes=[])
    X = np.concatenate(Z, 1)
    if give:
        return e, X @ V[:, :give]
    for k in range(min(top, len(e))):
        x = X @ V[:, k:k + 1]
        o['modes'].append(look(S, Y, P, x))
        if k == 0 and DRAW:
            for y0 in (-1.2, -.2, .8, 1.8):
                print('y', y0)
                draw(S, Y, x[:, 0] / abs(x).max() * 1e3, 1, y0)
    return o


def look(S, Y, P, x):
    """share of the energy of x that a field with the same fluxes and least diagonal cost keeps; flux potential's smoothness; harmonics (balls only)"""
    y = (Y.F @ x)[:, 0]
    q = {}
    w = 1 / np.sqrt(np.asarray(Y.F.multiply(Y.F).multiply(1 / Y.kd).sum(1)).ravel())
    q['odd'] = odd(S, Y, x)
    q['where'] = where(S, Y, x)
    q['flux_share'] = float((w * y) @ (w * y) / (nr(S.Dx(x))[0]**2))
    if abs(Y.rig.C0).max() < 100:
        r = Y.rig
        if not hasattr(P, 'mid'):
            P.mid, P.dirs = [], []
            for (i, j), sg in zip(Y.pi, Y.sg):
                a, b = Y.leaves[i], Y.leaves[j]                           # a holds the square; sg: b lies above a
                d = next(d for d in range(3) if abs((a.x0[d] + a.h if sg > 0 else a.x0[d]) - (b.x0[d] if sg > 0 else b.x0[d] + b.h)) < 1e-9 and all(max(a.x0[e], b.x0[e]) < min(a.x0[e] + a.h, b.x0[e] + b.h) - 1e-9 for e in range(3) if e != d))
                z = a.x0.copy()
                z[d] += a.h if sg > 0 else 0
                (X, W), _ = r.face_quad(z, a.h, d)
                P.mid.append(W @ X / W.sum()), P.dirs.append(d)
        B, deg = [], []
        for c, f in shapes(Y, None):
            v = np.zeros(len(y))
            for p, (i, j) in enumerate(Y.pi):
                X = P.mid[p]
                n = (X - r.C1) / np.linalg.norm(X - r.C1)
                v[p] = np.cross(f(n[None])[0], n)[P.dirs[p]] * Y.area[p]
            B.append(v), deg.append(c)
        B = np.array(B).T
        for D in (1, 2, 3):
            C = B[:, np.array(deg) <= D] * w[:, None]
            s, *_ = np.linalg.lstsq(C, w * y, rcond=1e-12)
            q['deg%d' % D] = float(1 - nr(w * y - C @ s)**2 / nr(w * y)**2)
    return q


def where(S, Y, x, k=10):
    """leaves that hold most of the energy of x: share, place, direction from the vessel's centre, wet share, wet box, velocity share a direction"""
    D = [float((S.roots[i].full() @ x[S.cols[i]])[:, 0] @ (S.roots[i].full() @ x[S.cols[i]])[:, 0]) for i in range(S.nl)]
    D = np.array(D) / sum(D)
    o = np.argsort(-D)
    out = dict(ninety=int((np.cumsum(D[o]) < .9).sum()) + 1, leaves=S.nl, list=[])
    for i in o[:k]:
        l = Y.leaves[i]
        c = l.a + l.l / 2 - Y.rig.C1
        R = S.roots[i].full()
        z = x[S.cols[i]][:, 0]
        comp = [float(np.linalg.norm(R[:, S.cols[i] % 3 == d] @ z[S.cols[i] % 3 == d])**2) for d in range(3)]
        out['list'].append((round(float(D[i]), 3), l.I, np.round(c / np.linalg.norm(c), 2).tolist(), float('%.1e' % (l.vol / l.h**3)), np.round(l.l / l.h, 3).tolist(), np.round(np.array(comp) / sum(comp), 2).tolist()))
    return out


def show(case, arm, o):
    print(case, arm, 'low', ' '.join('%.4f' % v for v in o['low'][:10]), 'high %.3f' % o['high'][-1])
    for m in o['modes'][:4]:
        w = m.pop('where')
        print('   ', {k: round(v, 3) for k, v in m.items()}, 'ninety %d of %d' % (w['ninety'], w['leaves']))
        for t in w['list'][:LIST]:
            print('       ', *t)
        m['where'] = w


def odd(S, Y, x):
    """balls: share of the integral of u.u that is odd about the film's middle surface, from the velocity at points across the film in the ten leaves with most energy"""
    from geom import A, Bb, gauss01
    r = Y.rig
    if abs(r.C0).max() > 100:
        return 0.
    t, W = gauss01(6)
    E = np.array([nr(S.roots[i].full() @ x[S.cols[i]])[0]**2 for i in range(S.nl)])
    o = e = 0.
    Sp = Y.sp
    for i in np.argsort(-E)[:10]:
        l = Y.leaves[i]
        g = np.random.default_rng(1).random((400, 3)) * l.h + l.x0
        n = (g - r.C1) / nr((g - r.C1).T)[:, None]
        # the ray from the vessel's centre: outer wall at Bb, inner where |C1 + t n - C0| = A
        b = (n * (r.C1 - r.C0)).sum(1)
        ti = -b + np.sqrt(b * b - ((r.C1 - r.C0)**2).sum() + A * A)
        mid = r.C1 + n * (ti + Bb)[:, None] / 2
        ok = ((mid > l.x0) & (mid < l.x0 + l.h)).all(1)
        if not ok.any():
            continue
        n, ti = n[ok], ti[ok]
        q, X27 = Sp.local(i)
        c = x[(3 * q[:, None] + np.arange(3)).ravel()].reshape(-1, 3)
        from space import tens, bern
        U = []
        for tt in t:
            X = r.C1 + n * (ti + (Bb - ti) * tt)[:, None]
            f = tens([bern((X[:, d] - l.a[d]) / l.l[d], 2) for d in range(3)]) @ X27
            U.append(r.fields(X)[0][:, None] * (f @ c))
        U = np.array(U)
        a, b = (U + U[::-1]) / 2, (U - U[::-1]) / 2
        e += float((W[:, None, None] * a * a).sum()) / len(n) * l.vol
        o += float((W[:, None, None] * b * b).sum()) / len(n) * l.vol
    return o / (o + e)


def draw(S, Y, x, comp, y0, n=33, lo=20., hi=75.):
    """the factor p (field over w) of one component on circles across the film, in the plane y = const through the vessel's centre: rows = angle, columns = place across the film"""
    from space import tens, bern
    from geom import A, Bb
    r, Sp = Y.rig, Y.sp
    for th in np.radians(np.linspace(lo, hi, n)):
        out = []
        for tt in (.1, .3, .5, .7, .9):
            m = np.array([np.cos(th), 0, np.sin(th)])
            c1, c0 = r.C1 + [0, y0, 0], r.C0
            R1 = np.sqrt(Bb**2 - y0**2)
            e = c1 - c0
            b = m @ e
            a = -b + np.sqrt(b * b - e @ e + A * A)
            X = c1 + m * (a + (R1 - a) * tt)
            i = next(i for i, l in enumerate(Y.leaves) if (X >= l.x0).all() and (X < l.x0 + l.h).all())
            l = Y.leaves[i]
            q, M = Sp.local(i)
            f = tens([bern((X[None, d] - l.a[d]) / l.l[d], 2) for d in range(3)]) @ M
            out.append(float((f @ x[3 * q + comp])[0]))
        print('%5.1f' % np.degrees(th), Y.leaves[i].I, ' '.join('%9.2f' % v for v in out))


def soft(S, P, Y, cyc, k, m, seed=11):
    """k random fields in the rows after m steps of x <- x - cycle(K x), each step made orthonormal in energy: what the cycle leaves slowest"""
    x = P.back(np.random.default_rng(seed).standard_normal((Y.n, k)) / np.sqrt(Y.kd)[:, None])
    for i in range(m):
        d = S.Dx(x)
        r = np.linalg.cholesky(d.T @ d).T
        x = np.linalg.solve(r.T, x.T).T
        x = P.back(x - cyc(P.rest(S.Dty(np.linalg.solve(r.T, d.T).T))))
    n = nr(S.Dx(x))
    return x / n, n
