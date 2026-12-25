"""reference: Q2 / linear discontinuous pressure on a mesh fitted to the scene, graded to every edge.
Mesh = tensor grid of index lines; every solid is a hole in index space; tilted boxes by bilinear blocks."""
import math, sys, json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scene


def graded(a, b, s, r, hm):
    """points from a to b, first steps s at both ends, growing by r, at most hm"""
    L = b - a; u = [0.0]; st = s
    while u[-1] < L / 2:
        u.append(u[-1] + st); st = min(st * r, hm)
    u = np.array(u) * (L / 2) / u[-1]
    return np.concatenate([a + u, (b - u)[::-1][1:]])


def one(a, b, s, r, hm, end):
    """graded towards one end only"""
    u = [0.0]; st = s
    while u[-1] < b - a:
        u.append(u[-1] + st); st = min(st * r, hm)
    u = np.array(u) * (b - a) / u[-1]
    return a + u if end == 0 else (b - u)[::-1]


def mesh(kind, g, r=1.35, hm=0.3, eps=0.06):
    C, S, mv = scene.scene(kind, g)
    s = eps * min(g, 1.0) if kind != 'far' else 0.02
    if kind.startswith('box') or kind == 'far':
        P = S[0]
        if kind == 'far':
            k = np.argmin(P.sum(1)); P = np.roll(P, -k, 0)
            a = math.atan2(P[1, 1] - P[0, 1], P[1, 0] - P[0, 0])
        X0, X1 = C[:, 0].min(), C[:, 0].max(); Y0, Y1 = C[:, 1].min(), C[:, 1].max()
        bx = np.array([[X0, X0, X0, X0], [P[0, 0], P[0, 0], P[3, 0], P[3, 0]], [P[1, 0], P[1, 0], P[2, 0], P[2, 0]], [X1] * 4])
        by = np.array([[Y0, P[0, 1], P[3, 1], Y1], [Y0, P[0, 1], P[3, 1], Y1], [Y0, P[1, 1], P[2, 1], Y1], [Y0, P[1, 1], P[2, 1], Y1]])
        L = [bx[1, 1] - X0, np.hypot(*(P[1] - P[0])), X1 - bx[2, 1]]; H = np.hypot(*(P[3] - P[0]))
        gy = by[1, 1] - Y0
        u = [one(0, 1, s / L[0], r, hm / L[0], 1), graded(0, 1, s / L[1], r, hm / 2 / L[1]), one(0, 1, s / L[2], r, hm / L[2], 0)]
        v = [graded(0, 1, eps, r, .16) if kind != 'far' else one(0, 1, .02 / gy, r, hm / gy, 1), graded(0, 1, s / H, r, hm / H), one(0, 1, s / (Y1 - by[1, 2]), r, hm / (Y1 - by[1, 2]), 0)]
        def fine(l):
            o = [l[0]]
            for a, b in zip(l[:-1], l[1:]): o += [(a + b) / 2, b]
            return np.array(o)
        u = [fine(q) for q in u]; v = [fine(q) for q in v]
        nx = [len(q) - 1 for q in u]; ny = [len(q) - 1 for q in v]; X = np.zeros((sum(nx) + 1, sum(ny) + 1)); Y = X.copy()
        ox = np.cumsum([0] + nx); oy = np.cumsum([0] + ny)
        for i in range(3):
            for j in range(3):
                a = u[i][:, None]; b = v[j][None, :]
                f = lambda q: (1 - a) * (1 - b) * q[i, j] + a * (1 - b) * q[i + 1, j] + (1 - a) * b * q[i, j + 1] + a * b * q[i + 1, j + 1]
                X[ox[i]:ox[i + 1] + 1, oy[j]:oy[j + 1] + 1] = f(bx); Y[ox[i]:ox[i + 1] + 1, oy[j]:oy[j + 1] + 1] = f(by)
        ex = lambda n, o: np.arange((n[-1] and sum(n)) // 2)
        NX, NY = sum(nx) // 2, sum(ny) // 2; hole = np.zeros((NX, NY), int) - 1
        hole[ox[1] // 2:ox[2] // 2, oy[1] // 2:oy[2] // 2] = 0
        return X, Y, hole, C, S, mv
    vs = np.concatenate([C] + S); xs = np.unique(np.round(vs[:, 0], 12)); ys = np.unique(np.round(vs[:, 1], 12))
    def line(c, lo, hi):
        o = [c[0]]
        for a, b in zip(c[:-1], c[1:]):
            q = one(a, b, s, r, hm, 1) if a == lo else one(a, b, s, r, hm, 0) if b == hi else graded(a, b, min(s, (b - a) * eps), r, min(hm, (b - a) / 6))
            o += list(q[1:])
        o = np.array(o); return np.sort(np.concatenate([o, (o[1:] + o[:-1]) / 2]))
    lo, hi = C.min(0), C.max(0)
    if kind in ('chamber', 'plug', 'pair', 'blade', 'nook', 'slot', 'comb', 'cee', 'combw', 'dam', 'fins', 'valve'):
        x = line(xs, -9 if kind == 'nook' else lo[0], hi[0]); y = line(ys, -9, hi[1])
    else:                                    # the film's far wall gets a graded mesh too
        x = line(xs, lo[0], hi[0]); y = line(ys, -9 if kind == 'edge' else lo[1], hi[1])
    X, Y = np.meshgrid(x, y, indexing='ij'); cx = (X[1::2, 1::2]).ravel(); cy = (Y[1::2, 1::2]).ravel()
    def inside(P):
        q = np.zeros(len(cx), bool)
        for (xa, ya), (xb, yb) in zip(P, np.roll(P, -1, 0)):
            c = (ya > cy) != (yb > cy)
            with np.errstate(all='ignore'): q ^= c & (cx < xa + (cy - ya) * (xb - xa) / (yb - ya))
        return q
    hole = np.where(inside(C), -1, 99)
    for k, P in enumerate(S): hole[inside(P)] = k
    return X, Y, hole.reshape(X[1::2, 1::2].shape), C, S, mv


LAST = {}


def solve(kind, g, **k):
    X, Y, hole, C, S, mv = mesh(kind, g, **k); nx, ny = X.shape; N = nx * ny
    el = np.argwhere(hole < 0); I = el[:, 0] * 2; J = el[:, 1] * 2
    nod = np.stack([(I + a) * ny + (J + b) for a in range(3) for b in range(3)], 1)
    q, w = np.polynomial.legendre.leggauss(3); q = (q + 1) / 2; w = w / 2
    L = lambda t: (np.array([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)]), np.array([4 * t - 3, 4 - 8 * t, 4 * t - 1]))
    xe = X.ravel()[nod]; ye = Y.ravel()[nod]; n = len(el); Ke = np.zeros((n, 18, 18)); Be = np.zeros((n, 3, 18))
    xc = xe.mean(1); yc = ye.mean(1); lx = np.ptp(xe, 1); ly = np.ptp(ye, 1)
    for i in range(3):
        for j in range(3):
            f, df = L(q[i]); e, de = L(q[j]); Nn = np.outer(f, e).ravel(); Nr = np.outer(df, e).ravel(); Ns = np.outer(f, de).ravel()
            a = xe @ Nr; b = xe @ Ns; c = ye @ Nr; d = ye @ Ns; D = a * d - b * c; assert (D > 0).all()
            gx = (d[:, None] * Nr - c[:, None] * Ns) / D[:, None]; gy = (-b[:, None] * Nr + a[:, None] * Ns) / D[:, None]
            W = D * w[i] * w[j]; z = 0 * gx; r2 = 2 ** .5
            E = np.stack([np.concatenate([r2 * gx, z], 1), np.concatenate([z, r2 * gy], 1), np.concatenate([gy, gx], 1)], 1)
            Ke += np.einsum('e,eka,ekb->eab', W, E, E); dv = np.concatenate([gx, gy], 1)
            P = np.stack([np.ones(n), (xe @ Nn - xc) / lx, (ye @ Nn - yc) / ly], 1); Be += np.einsum('e,ep,ea->epa', W, P, dv)
    dof = np.concatenate([nod, nod + N], 1); A = sp.csr_matrix((Ke.ravel(), (np.repeat(dof, 18, 1).ravel(), np.tile(dof, (1, 18)).ravel())), (2 * N, 2 * N))
    B = sp.csr_matrix((Be.ravel(), (np.repeat(np.arange(3 * n).reshape(n, 3), 18, 1).ravel(), np.tile(dof, (1, 3)).ravel())), (3 * n, 2 * N))
    own = np.full(N, -5); own[nod.ravel()] = -1                         # free
    bd = np.zeros((nx, ny), bool); 
    solid = np.full((nx, ny), -1)
    pad = np.full((hole.shape[0] + 2, hole.shape[1] + 2), 99); pad[1:-1, 1:-1] = hole
    for a in range(nx):
        ia = [a // 2 + 1] if a % 2 else [a // 2, a // 2 + 1]
        for b in range(ny):
            ib = [b // 2 + 1] if b % 2 else [b // 2, b // 2 + 1]; v = pad[np.ix_(ia, ib)].max(); solid[a, b] = v
    s = solid.ravel(); free = (own == -1) & (s < 0); U = np.zeros((2 * N, 3 * len(mv)))
    for k_, b in enumerate(mv):
        c = S[b].mean(0); m = s == b; x = X.ravel()[m] - c[0]; y = Y.ravel()[m] - c[1]; m = np.flatnonzero(m)
        U[m, 3 * k_] = 1; U[m + N, 3 * k_ + 1] = 1; U[m, 3 * k_ + 2] = -y; U[m + N, 3 * k_ + 2] = x
    F = np.flatnonzero(np.r_[free, free]); d = 1 / np.sqrt(A.diagonal()[F]); Sc = sp.diags(d); Aff = Sc @ A[F][:, F] @ Sc; Bf = B[:, F] @ Sc
    t = sp.diags(1 / np.sqrt(np.maximum(np.asarray(Bf.multiply(Bf).sum(1)).ravel(), 1e-300))); Bf = t @ Bf; ep = 1e-11
    rhs = np.vstack([-(Sc @ (A[F] @ U)), -(t @ (B @ U))]); K = sp.bmat([[Aff, Bf.T], [Bf, -ep * sp.eye(3 * n)]]).tocsc(); K0 = sp.bmat([[Aff, Bf.T], [Bf, None]]).tocsr()
    lu = spl.splu(K, permc_spec='COLAMD'); z = lu.solve(rhs)
    for _ in range(12): z += lu.solve(rhs - K0 @ z)
    V = U.copy(); V[F] = Sc @ z[:len(F)]
    LAST.update(X=X.ravel(), Y=Y.ravel(), V=V.reshape(2, N, -1), wet=own == -1)
    return V.T @ (A @ V), dict(n=int(len(F)), res=float(abs(K0 @ z - rhs).max()), div=float(abs(B @ V).max()))


if __name__ == '__main__':
    out = open(sys.argv[2], 'a')
    for c in sys.argv[1].split(','):
        kind, g = c.split(':')
        for r in (1.6, 1.35):
            t = time.time(); R, i = solve(kind, float(g), r=r, hm=.3 if r > 1.5 else .2, eps=.12 if r > 1.5 else .06); out.write(json.dumps(dict(kind=kind, g=float(g), r=r, R=R.tolist(), t=time.time() - t, **i)) + '\n'); out.flush(); print(kind, g, r, np.diag(R), i, round(time.time() - t, 1), flush=True)
