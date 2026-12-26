"""What a form must offer to the tests: near(sc, P, off, h, q, w, a, X) -> (E, V).
sc scene (iface.py), P poses (bodies, 3), off corner of the lattice, h size, a = density over step (0: at rest).
q (columns, bodies, 3) given speeds; w list, one a column: None (old flow nothing) or a function points (n, 2) -> (n, 2), taken as nothing inside solids.
E (columns,) least of a/2 int |v - w|^2 + int D(v):D(v) over the flows the form allows; V (columns, n, 2) the flow at X, the rigid speed inside a body, 0 outside the room.
At most ONE column may have a w that is not None."""
import numpy as np, iface
from iface import placed, solid_at, rigid, nbody, inpoly


def fillin(sc, P, q, X, V):
    S = placed(sc, P); s = solid_at(S, X); room = np.any([inpoly(r, X) for r in sc['wall']['rooms']], 0); V[:, ~room] = 0
    for i in np.unique(s[s >= 0]):
        m = s == i; b = S[i]['body']
        for j in range(len(q)): V[j, m] = rigid(X[m], S[i]['ref'], q[j][b]) if b >= 0 else 0
    return V


class Present:
    """the present form; small=False switches its small cells off (control)"""
    def __init__(s, small=True): s.small = small
    def build(s, sc, P, off, h, a):
        import present as px
        if not s.small:
            if not hasattr(px, 'Ratio0'): px.Ratio0 = px.Ratio
            class R(px.Ratio0):
                def __call__(r, *z): return np.minimum(np.asarray(px.Ratio0.__call__(r, *z)), .5)
            px.Ratio = R
        return px.space(sc, P, h, off, rho=a, dt=1.)
    def near(s, sc, P, off, h, q, w, a, X):
        S = s.build(sc, P, off, h, a); n = 2*S.ns; m = len(q); s.S = S; K = (S.MM+S.A).tocsr() if a else S.A.tocsr(); r = np.zeros((S.N, m)); c0 = np.zeros(m)
        for j, f in enumerate(w):
            if f is not None: c = f(S.X); W = S.W*a; r[:, j] = S.V[0].T@(W*c[:, 0])+S.V[1].T@(W*c[:, 1]); c0[j] = W@(c**2).sum(1)
        U = np.zeros((S.N, m)); U[n:] = np.array(q, float).reshape(m, -1).T; x, p = S.kkt(K, np.arange(n))((r-K@U)[:n], -(S.B@U)); v = U.copy(); v[:n] = x
        E = .5*((v*(K@v)).sum(0)-2*(v*r).sum(0)+c0+(p*(S.C@p)).sum(0)); V = np.array([S.at(X, [v[:, j]])[0] for j in range(m)]); s.info = dict(unknowns=int(S.N+S.B.shape[0]), rows=int(S.B.shape[0]), sizes=S.tree.H[np.unique(S.leaf[S.has])])
        return E, fillin(sc, P, q, X, V)


class Second:
    """the second form"""
    def near(s, sc, P, off, h, q, w, a, X):
        import zpot, zpot_space as zs
        nb = nbody(sc); m = len(q); jw = [j for j in range(m) if w[j] is not None]; f = w[jw[0]] if jw else None; assert len(jw) < 2; S = placed(sc, P); E = np.zeros(m); V = np.zeros((m, len(X), 2)); U = np.zeros((3*nb+(f is not None), m)); U[:3*nb] = np.array(q, float).reshape(m, -1).T; s.info = dict(unknowns=0, rows=0, sizes=[])
        if jw: U[3*nb, jw[0]] = 1
        for bit, _ in zpot.alive_bits(sc):
            sp = zs.Space(sc, bit, S, h, off, rho_dt=a, old=f); A = sp.level(); Z = zs.direct(A, U); E += .5*sum(((R@Z[ix]+T@U)**2).sum(0) for R, T, ix in zip(A.R, A.T, A.ix)); G = sp.G; i = np.flatnonzero(zpot.kn.where(X, G.seg, G.circ)); V[:, i] = np.moveaxis(zpot.Field(sp, A, Z, U[:3*nb])(X[i])[:, :2], 1, 2); s.info['unknowns'] += int(A.n); s.info['sizes'] += [h]*len(sp.cell)
        return E, fillin(sc, P, q, X, V)


class Calm:
    """R5W2: lattice corner rows, film flow where the walls are near"""
    def __init__(s, **k): s.k = k
    def near(s, sc, P, off, h, q, w, a, X):
        import calm; from row import Body; S = placed(sc, P); b = S[0]; ref = np.array(b['ref'])
        if b['disc'] is not None: x, y, r = b['disc']; t = 2*np.pi*(np.arange(96)+.234)/96; p = np.array([x, y])+r*np.stack([np.cos(t), np.sin(t)], 1)
        else: p = np.array(b['conv'][0])
        B = Body(p-ref, ref); V = np.array([z[0] for z in q], float).T; F = calm.Pose(B, np.zeros(3), h, np.asarray(off), a, **s.k); E = np.diag(F.solve(V, w)).copy(); s.info = dict(unknowns=F.unk, rows=F.nrow, sizes=[h], res=F.res)
        return E, fillin(sc, P, q, X, F.at(X, V))


FORMS = dict(T=Calm, T10=lambda: Calm(nq=14), Tc=lambda: Calm(rows='cell'), O=lambda: Calm(kind='O'))
