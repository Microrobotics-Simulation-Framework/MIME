"""fref.py: the answer of the system as stored BY FACE: least energy with W (F u - psi) = 0 and Bm u = gm, the stored doubles taken as exact; residuals, rows and energies in double-double. Corrections from the direct solver of corr.py, its rows either the volume rows of the leaves or one row a cut of the forest."""
import numpy as np, scipy.sparse as sp
from dd import DD, mv, tm
import maps, corr
nr = np.linalg.norm

def answer(sy, K, F, psi, gm, D0, cut, w, cap, rounds=30, cc=None):
    nl = sy.nl; Kt, Ft, Bt, Wt = K.T.tocsr(), sy.FT, sy.BmT, sy.W.T.tocsr()
    if cut: Z, tr, _ = maps.cuts(sy.ends, cap, nl); Z = Z[tr].tocsr(); ZF = (Z @ sy.F).tocsr(); q = 1 / np.sqrt(np.asarray((ZF @ sp.diags(w)).multiply(ZF).sum(1)).ravel()); ZT = Z.T.tocsr()
    else: Z, q, ZT = sy.W.tocsr(), sy.m00, Wt; ZF = (Z @ sy.F).tocsr()
    nt = len(q); C = cc or corr.Corr(K, sp.vstack([sp.diags(q) @ ZF, sy.Bm]).tocsr(), corr.level(K, np.repeat(np.arange(nl), 81), sy.n), True, 1e-9); C.Z = []
    U, t, pm = DD(np.zeros_like(F)), DD(np.zeros_like(psi)), DD(np.zeros_like(gm)); h = []; fn = np.maximum(nr(F, axis=0), 1e-300); n2 = lambda x: float(x.max())
    for it in range(rounds + 1):
        V = mv(K, U); r = DD(F) - mv(Kt, V) - mv(Ft, t) - mv(Bt, pm); c = mv(Z, DD(psi) - mv(sy.F, U)); g = DD(gm) - mv(sy.Bm, U); en = np.maximum(nr(V.f(), axis=0), 1e-300)
        i = dict(ru=n2(nr(np.sqrt(sy.di)[:, None] * r.f(), axis=0) / en) if it else 1., rp=n2(np.sqrt((abs(q[:, None] * c.f())**2).sum(0) + nr(g.f(), axis=0)**2) / en) if it else 1.)
        if h: i['dE'] = h[-1]['step']
        h.append(i)
        if it == rounds or (it > 3 and (h[-2]['step'] < 1e-20 and max(i['ru'], i['rp']) < 1e-17 or it > 12 and min(x['step'] for x in h[-6:-1]) > .3 * min(x['step'] for x in h[:-6]))): break
        du, dp = C(r.f(), np.concatenate([q[:, None] * c.f(), g.f()])); h[-1]['step'] = n2(nr(K @ du, axis=0) / np.maximum(nr(K @ (U.f() + du), axis=0), 1e-300))
        U = U + du; t = t + mv(ZT, DD(q[:, None] * dp[:nt])); pm = pm + dp[nt:]
        if not np.isfinite(h[-1]['step']): break
    V = mv(K, U); c = tm(F, U); E = ((DD(D0) - c - c.T) + tm(V, V)).f(); return U.f(), V.f(), (E + E.T) / 2, dict(ru=h[-1]['ru'], rp=h[-1]['rp'], last=h[-2]['step'] if len(h) > 1 else None, its=len(h), hist=[x.get('step') for x in h]), C
