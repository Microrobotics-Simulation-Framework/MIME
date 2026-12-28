"""python run.py OUT name[,cell=1][,parts=1][,rho=0][,nf=3]... : one line a run, errors against own triangles"""
import sys, time, numpy as np, json
sys.stdout.reconfigure(line_buffering=True)
from tri import mesh, points, fem
from form import Form, Body, loads, compare
import scenes
def chain_parts(n, a):                             # n pieces along the rest axis 1
    return None if n == 1 else (lambda mid: [np.flatnonzero((np.clip(((mid[:, 0]/a+.5)*n).astype(int), 0, n-1) == j)) for j in range(n)])
def build(sc, cell=1., parts=1, nf=3, other=True, hb=.5):
    return [Body(b['P'], b['mp'], b['mu'], hb=hb*cell, nfine=nf, parts=chain_parts(parts, np.ptp(b['P'][:, 0])), other=other, seg=.08) for b in sc]
def alloads(bs, sc):
    o = []
    for i, (b, q) in enumerate(zip(bs, sc)): o += loads(b.poly, i, *( (q['mp'], np.ptp(q['P'], axis=0)) if q['mu'] < 1e5 else ()))
    return o
def truth(bs, sc, room=(8., 6.), rho=0., f=1.):
    near = []
    r = []
    for g in (1.5*f, f):
        M = mesh([b.poly for b in bs], room, g, layer=rho**-.5 if rho else None); L = alloads(bs, sc); P = fem(M, [b['mu'] for b in sc], L, rho=rho)[0]; r.append(P)
    return M, L, r[1], abs(compare(r[0], r[1])[0]).max(), abs(compare(r[0], r[1])[1]).max()
def one(sc, name, cell=1., parts=1, nf=3, rho=0., missed=1, other=1, f=1., q=5, fp=0, hb=.5, keep=None, room=(8., 6.), rule=4.):
    t = time.time(); bs = build(sc, cell, int(parts), int(nf), bool(other), hb); K = keep if keep else truth(bs, sc, room, rho, f); M, L, P, own, ownm = K; t1 = time.time(); F = Form(bs, room, h=cell, rho=rho, missed=bool(missed), rule=rule); pt = points(M if not fp else mesh([b.poly for b in bs], room, fp, layer=rho**-.5 if rho else None), int(q)); Q = F.solve(pt, L); e, g = compare(Q, P)
    print(json.dumps(dict(name=name, cell=cell, parts=parts, nf=nf, rho=rho, missed=missed, other=other, hb=hb, worst=round(float(e[abs(e).argmax()]), 2), mix=[round(float(g[0]), 2), round(float(g[-1]), 2)], single=[round(float(v), 2) for v in e], own=round(float(own), 3), ownmix=round(float(ownm), 3), N=F.N, rank=F.rank, q=q, fp=fp, pts=len(pt[0]), tri=len(M[1]), s=[round(t1-t, 1), round(time.time()-t1, 1)]))); return K
if __name__ == '__main__':
    out = None
    for a in sys.argv[1:]:
        n, *o = a.split(','); one(scenes.get(n), n, **{k: float(v) for k, v in (q.split('=') for q in o)})
