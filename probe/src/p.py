"""p.py SCENE [h=] [L=] [move=] [tag=]: the velocity-pressure solver, unchanged, and its velocity at the asked points"""
import numpy as np, com, disc, d2
from geom import Rig
from graph import Graph
from loop import Sys, direct
from ploop import loop
nm, kw = com.args(); C = com.Case(nm, kw); r = Rig(C.b, C.cav, C.mid, C.h, C.L, 3.0); dc = disc.Disc(r); dc.assemble(); F, G, D0 = dc.F, dc.G, dc.D0; S = Sys(d2.Diag(dc)); g = Graph(dc, S.B); Er = lambda U, DU: D0 - F.T @ U - (F.T @ U).T + DU.T @ DU
R, U = loop(S, F, G, 80, start=g.start, read=g.read, pj=g.pj, back=g.T); dr = R['steps'] is None
if dr: U = direct(S, F, G, lambda *x: None)[0]
D = Er(U, S.l.Dx(U)); V = np.zeros((len(C.X), 3, C.nt))
for i, x in enumerate(C.X):
    for k in range(r.L, -1, -1):
        I = tuple(int(v) for v in np.floor((x - r.org) / r.hk(k))); il = dc.leafid.get((k, I))
        if il is not None: break
    lf = dc.leaves[il]; cf = dc.cell(k, I); gsh, gow = dc.gather(k, I); keys = sorted({kk for q in gsh for kk, _ in q}, key=lambda z: z[1:]); loc = {kk: j for j, kk in enumerate(keys)}; H = np.zeros((len(gsh) + len(gow), len(keys) + len(gow)))
    for j, q in enumerate(gsh):
        for kk, w_ in q: H[j, loc[kk]] = w_
    H[len(gsh):, len(keys):] = np.eye(len(gow)); P = x[None]; f = np.concatenate([disc.lattice_eval(lf.x0, lf.h, P)[:, cf.sh], cf.own_eval(P)], 1) @ H; w, _, qs, _, _ = r.fields(P)
    V[i] = w[0] * np.einsum('j,jct->ct', f[0], U[dc.cols[il]].reshape(-1, 3, C.nt)); V[i] += np.concatenate([qs[0, j] * r.V(P, j)[0] for j in range(r.nb)], 1)
C.put('P', D, V, n=dc.n, leaves=len(dc.leaves), steps=R['steps'], reason=R['reason'], direct=dr, bytes=S.sv.bytes()['total'])
