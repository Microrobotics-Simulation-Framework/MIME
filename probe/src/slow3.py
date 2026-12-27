"""Where does the slowest vector of helper x matrix sit? Lanczos with all vectors kept (additive helper)."""
import sys, json, numpy as np, l3b, os
def look(d):
    K = d['K']; U = d['U']; A = lambda x: K @ x - (U @ (U.T @ x) if U.shape[1] else 0); LL = d['fine'] + d['rest']; M = lambda r: sum(q(r) for q in LL); n = d['n3']; rng = np.random.default_rng(1); r = A(M(rng.normal(size=(n, 1)))); V = []; Z = []; z = M(r); b = np.sqrt((r * z).sum()); a_, b_ = [], []
    for it in range(d['mx']):
        V.append((r / b)[:, 0]); Z.append((z / b)[:, 0]); r = A(Z[-1][:, None]); a = (r[:, 0] @ Z[-1]); a_.append(a)
        for _ in range(2): c = np.array(Z) @ r[:, 0]; r = r - (np.array(V).T @ c)[:, None]
        z = M(r); b = np.sqrt((r * z).sum()); b_.append(b)
    e, S = np.linalg.eigh(np.diag(a_) + np.diag(b_[:-1], 1) + np.diag(b_[:-1], -1)); dg = K.diagonal(); lev = d['lev']; x0 = (d['pos'] + 1.5) / 2.**lev[:, None] - d['off']; x = np.repeat((x0 @ d['Q']), 1, 0); pl = d['pl']; nn = d['n']; comp = d['ac'] % 3
    print(json.dumps(dict(n=nn, L=d['L'], low=[float('%.3g' % q) for q in e[:8]], high=float('%.4g' % e[-1]), plate=pl.tolist())))
    for j in range(3):
        y = np.array(Z).T @ S[:, j]; q = y * y * dg; q /= q.sum(); ed = l3b.edgedist(x, pl); wall = np.minimum(x, nn - x).min(1); top = np.argsort(-q)[:6]
        print(json.dumps(dict(val=float('%.3g' % e[j]), levels=[round(float(q[lev == l].sum()), 3) for l in range(lev.max() + 1)], comp=[round(float(q[comp == k].sum()), 2) for k in range(3)], edge_lt1=round(float(q[ed < 1].sum()), 2), edge_1_3=round(float(q[(ed >= 1) & (ed < 3)].sum()), 2), wall_lt1=round(float(q[wall < 1].sum()), 2), floor_lt1=round(float(q[x[:, 2] < 1].sum()), 2), number=round(float(1 / (q * q).sum())), top=[(int(lev[i]), int(comp[i]), x[i].round(2).tolist(), round(float(q[i]), 3)) for i in top])), flush=True)
kw = {}
for s in sys.argv[1:]:
    k, v = s.split('=', 1)
    try: kw[k] = json.loads(v)
    except Exception: kw[k] = v
l3b.run(look=look, **kw)
