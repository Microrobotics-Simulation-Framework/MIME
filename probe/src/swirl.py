"""a ball turning in a ball about their common axis: the one scalar speed in the half plane; same tree, weight and lift as rig.py"""
import sys, json
from rig import *
from rig import _K


def phi(R, a, inner):
    if inner: L = np.log((a + R) / (a - R)); f = 2 * a / (a * a - R * R) + L / R; df = 4 * a * R / (a * a - R * R) ** 2 - L / R ** 2 + 2 * a / (R * (a * a - R * R))
    else:
        L = np.log((R + a) / (R - a)); f = 2 * a / (R * R - a * a) - L / R; df = -4 * a * R / (R * R - a * a) ** 2 + L / R ** 2 + 2 * a / (R * (R * R - a * a))
        k = R > 60 * a; t = (a / R[k]) ** 2; r = R[k]; c = 4 * a ** 3
        f[k] = c / r ** 4 * (1 / 3 + 2 * t / 5 + 3 * t * t / 7); df[k] = -c / r ** 5 * (4 / 3 + 12 * t / 5 + 24 * t * t / 7)
    return f, df


def swirl(a, D, leaves, org, n, Lw='h', Ll=None, share='own', kind='form', nq=8):
    Ll = Lw if Ll is None else Ll; L = np.array(leaves); S = 1 << (L[:, 0].max() + 1); H = .5 ** L[:, 0]; X0 = org + L[:, 1:] * H[:, None]
    X, W, I = points(L, org, [Disc((0., 0.), a)], Disc((0., 0.), D), nq); T = (X - X0[I]) / H[I, None]; R = np.hypot(*X.T); e = X / R[:, None]; r = X[:, 0]
    fs = [phi(R, a, False), phi(R, D, True)] if kind == 'form' else [(1 / (R - a), -1 / (R - a) ** 2), (1 / (D - R), 1 / (D - R) ** 2)]
    P = fs[0][0] + fs[1][0]; dP = (fs[0][1] + fs[1][1])[:, None] * e; f = fs[0][0]; df = fs[0][1][:, None] * e; v = leafsize(leaves, S)
    def length(k):
        if k != 'leaf': return np.full(len(X), 1. if k == 'h' else k), np.zeros((len(X), 2))
        c = np.array([[v[((i + p) * (S >> k), (j + q) * (S >> k))] for p in (0, 1) for q in (0, 1)] for k, i, j in leaves])[I]; x, y = T.T
        return (np.stack([(1 - x) * (1 - y), (1 - x) * y, x * (1 - y), x * y], 1) * c).sum(1), np.stack([(np.stack([y - 1, -y, 1 - y, y], 1) * c).sum(1), (np.stack([x - 1, 1 - x, -x, x], 1) * c).sum(1)], 1) / H[I, None]
    l, dl = length(Lw); w = 1 / (1 + l * P); dw = -(w * w)[:, None] * (dl * P[:, None] + l[:, None] * dP)
    if share == 'own': l, dl = length(Ll); q = 1 / (1 + l * P); dq = -(q * q)[:, None] * (dl * P[:, None] + l[:, None] * dP); s = l * f * q; ds = (dl * f[:, None] + l[:, None] * df) * q[:, None] + (l * f)[:, None] * dq
    else: s = f / P; ds = df / P[:, None] - (f / P ** 2)[:, None] * dP
    ax, bx = q2(T[:, 0]); ay, by = q2(T[:, 1]); h = 1 / H[I, None]; N = np.einsum('pi,pj->pij', ax, ay).reshape(-1, 9)
    Fx = np.einsum('pi,pj->pij', bx, ay).reshape(-1, 9) * h * w[:, None] + N * dw[:, :1]; Fy = np.einsum('pi,pj->pij', ax, by).reshape(-1, 9) * h * w[:, None] + N * dw[:, 1:]; N = N * w[:, None]
    # energy r^2 |grad(u/r)|^2 2 pi r = 2 pi r ((u_r - u/r)^2 + u_z^2)
    G = np.stack([Fx - N / r[:, None], Fy]); g = np.stack([r * ds[:, 0], r * ds[:, 1]]); om = W * 2 * np.pi * r
    key = {}; ro, co, va = [], [], []; lv = set(leaves)
    for m, (k, i, j) in enumerate(leaves):
        t = S >> (k + 1)
        for p in range(3):
            for b in range(3):
                z = ((2 * i + p) * t, (2 * j + b) * t); par = None; row = 9 * m + 3 * p + b
                if k and (p == 1) != (b == 1):
                    di, dj = (0, b - 1) if p == 1 else (p - 1, 0); Q = (k - 1, (i + di) >> 1, (j + dj) >> 1)
                    if Q in lv and Q[1:] != (i >> 1, j >> 1): par = Q
                ent = [(z, 1.)] if par is None else [((((2 * (i >> 1) + c) * 2 * t, z[1]) if p == 1 else (z[0], (2 * (j >> 1) + c) * 2 * t)), y) for c, y in enumerate((3 / 8, 3 / 4, -1 / 8)[::-1] if (i if p == 1 else j) % 2 else (3 / 8, 3 / 4, -1 / 8))]
                for y, c in ent:
                    if y[0] > 0: ro.append(row); co.append(key.setdefault(y, len(key))); va.append(c)      # nothing on the axis
    ne = len(L); C = sp.csr_matrix((va, (ro, co)), (9 * ne, len(key))); o = np.argsort(I, kind='stable'); st = np.searchsorted(I[o], np.arange(ne + 1)); A = np.zeros((ne, 9, 9)); b = np.zeros((ne, 9))
    for m in range(ne):
        k = o[st[m]:st[m + 1]]
        if len(k): Gk = G[:, k]; A[m] = np.einsum('cpi,cpj,p->ij', Gk, Gk, om[k], optimize=True); b[m] = np.einsum('cpi,cp,p->i', Gk, g[:, k], om[k], optimize=True)
    i = np.arange(9 * ne).reshape(-1, 9); A = (C.T @ sp.csr_matrix((A.ravel(), (np.repeat(i, 9, 1).ravel(), np.tile(i, (1, 9)).ravel()))) @ C).tocsr(); b = C.T @ b.ravel(); d = A.diagonal(); k = np.flatnonzero(d > 1e-26 * d.max()); Q = sp.diags(d[k] ** -.5)
    A = (Q @ A[k][:, k] @ Q).tocsc(); b = Q @ b[k]; lu = sla.splu(A + 1e-14 * sp.eye(len(k))); x = lu.solve(-b)
    for _ in range(5): x += lu.solve(-b - A @ x)
    return float((om * (g ** 2).sum(0)).sum() + 2 * x @ b + x @ (A @ x)), float(np.linalg.norm(A @ x + b) / np.linalg.norm(b)), int((np.diff(st) > 0).sum())


if __name__ == '__main__':
    out = open(sys.argv[-1], 'w'); rng = np.random.default_rng(int(sys.argv[1])); D = 6.
    ARM = dict(P=dict(share='ratio'), W={}, R=dict(Lw='a'), N=dict(Lw='leaf'), PN=dict(share='ratio', Lw='leaf'), NW=dict(Lw='h', Ll='leaf'), Pd=dict(share='ratio', kind='dist'), Wd=dict(kind='dist'), Rd=dict(kind='dist', Lw='a'), Nd=dict(kind='dist', Lw='leaf'))
    for a in (1, .35, .1, .03, .01):
        org = np.array([0., -7 + rng.uniform(-.4, .4)])
        for nn, (rho, beta) in dict(c=(1.6, 1.), m=(3.2, .5), rho=(6.4, 1.), beta=(1.6, .25), f=(6.4, .25)).items():
            lv = tree([Disc((0., 0.), a)], Disc((0., 0.), D), org, 14, rho, beta)
            for v, k in ARM.items():
                E, res, nl = swirl(a, D, lv, org, 14, **{p: a if q == 'a' else q for p, q in k.items()})
                out.write(json.dumps(dict(fam='S', a=a, v=v, nest=nn, err=E / (8 * np.pi * a ** 3 / (1 - (a / D) ** 3)) - 1, res=res, leaves=nl)) + '\n'); out.flush()
