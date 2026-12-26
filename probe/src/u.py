"""u.py SCENE [h=] [L=] [move=] [tag=]: the divergence-free light field, unchanged, and its velocity at the asked points"""
import numpy as np, com, wall3
from upper3 import Points, Field, eps, IJ
nm, kw = com.args(); C = com.Case(nm, kw); g = (C.b, C.cav, C.mid, C.h, C.L, C.m); A = Points(*g, (6, 6, 10)); B = Points(*g, (8, 8, 12)); F = Field(A, B).solve(A); D = F.value(B); r = A.rig; own = {(l.k, l.I) for l in B.lv}; V = np.zeros((len(C.X), 3, C.nt)); nf = F.nf
for i, x in enumerate(C.X):
    for k in range(r.L, -1, -1):
        I = tuple(int(v) for v in np.floor((x - r.org) / r.hk(k)))
        if (k, I) in own: break
    P = x[None]; wj, bj = wall3.jets(P, F.S, F.nb); d, J = F.sp.at(k, I, P); z = F.Z.reshape(-1, nf, F.nt)[d]; w, J = wj[0], J[0]
    gA = np.einsum('mj,mkt->jkt', w[1:4] * J[:, :1] + w[0] * J[:, 1:4], z[:, :3]); V[i] += np.einsum('ijk,jkt->it', eps, gA)
    for b in range(F.nb):
        q = bj[0, b]; gp = np.einsum('mk,mt->kt', J[:, 1:4], z[:, 3 + b]); V[i] += np.einsum('ijk,j,kt->it', eps, q[1:4], gp); body = r.bodies[b]; y = x - body.centre; L = body.length
        for t in range(3):
            a = .5 * np.cross(np.eye(3)[t], y); V[i, :, 6 * b + t] += np.cross(q[1:4], a) + q[0] * np.eye(3)[t]                       # curl(B e x r / 2)
            V[i, :, 6 * b + 3 + t] += np.cross(q[1:4], -.5 * (y @ y) / L * np.eye(3)[t]) + q[0] * np.cross(-y / L, np.eye(3)[t])
C.put('U', D, V, n=F.info['unknowns'], factor=F.info['factor'], points=[A.n, B.n], leaves=len(A.lv))
