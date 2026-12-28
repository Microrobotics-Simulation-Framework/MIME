"""runs a list of scenes, one a step, with any solver; keeps what is judged. ref: python mmarch.py ref NAME Q"""
import sys, json, time, numpy as np, mscene as ms
def quad(sc, d=.05):
    """points and weights for the kinetic energy and mean speed of bodies"""
    X, _ = ms.points(sc, d); return X
def march(solve, seq, every=1000):
    old = None; o = []
    for i, sc in enumerate(seq):
        t = time.time(); r = solve(sc, old); nb = len(sc['bodies']); f = lambda X: r.flow(X)[-1]; P = [np.array(b['poly']) for b in sc['bodies']]; vol = []; mean = []; X = ms.points(sc, .15)[0]
        for p in P: z = ms.outline(p); v = f(z[:, :2]); vol.append(float((v*z[:, 2:]).sum())); mean.append(f(inner(p)).mean(0).tolist())
        rho = np.full(len(X), sc['fluid']['rho'])
        for p, b in zip(P, sc['bodies']): rho[ms.inpoly(X, p)] = b['mat']['rho']
        v = f(X); o.append(dict(W=float(r.W), F=np.asarray(r.F).tolist(), vol=vol, mean=mean, kin=float(.5*(rho*(v**2).sum(1)).mean()), P=np.asarray(r.P).tolist(), warn=bool(getattr(r, 'warn', False)), mark=float(getattr(r, 'mark', 0) or 0), sec=round(time.time()-t, 2), v=v.round(7).tolist() if i % every == 0 else None)); old = r if sc['a'] else None
        print(i, {k: x for k, x in o[-1].items() if k not in ('v', 'P')}, flush=True)
    return o
def inner(p, n=9):
    lo, hi = p.min(0), p.max(0); g = np.stack(np.meshgrid(*[lo[i]+(hi[i]-lo[i])*(np.arange(4*n)+.5)/(4*n) for i in (0, 1)], indexing='ij'), 2).reshape(-1, 2); return g[ms.inpoly(g, p)]
if __name__ == '__main__':
    import mref
    solve = lambda sc, old: mref.solve(sc, float(sys.argv[3]), old)
    M = ms.marches(); s = M[sys.argv[2]]; s = s[:int(sys.argv[4])] if len(sys.argv) > 4 else s; json.dump(march(solve, s), open('march_%s_%s.json' % (sys.argv[2], sys.argv[3]), 'w'))
