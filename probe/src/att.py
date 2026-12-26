"""variants of one plane flow code on a cut lattice. use(...) sets them; the base files are not changed.
quad: '' none, 'film' one more pressure function (square of the place along the piece) in long thin pieces, 'other' the same in all other cut pieces (control); split: cells holding a long thin piece cut again that many times"""
import numpy as np, scipy.sparse as sp
import pr, present
from geo import *
V = dict(plain=False, quad='', split=0, cube=False)
def use(**k): V.update(k)
class Split:
    def __init__(s, rat, box, k): s.r, s.box, s.f = rat, box, 2.**k; s.corners = rat.corners; s.look = rat.look
    def __call__(s, X, H):
        q = s.r(X, H); c = X+np.asarray(H)[:, None]/2
        for x, h in s.box: m = np.all((c > x) & (c < x+h), 1) & (H > h/s.f*(1+1e-9)); q[m] = np.maximum(q[m], 2.)
        return q
def shape(S):
    """thickness and length of every piece (from second moments), its long axis, its middle"""
    n = S.npc; A = np.where(S.has, S.area, 1); b = lambda v: np.bincount(S.pc, S.W*v, n)/A; c = np.stack([b(S.X[:, 0]), b(S.X[:, 1])], 1); d = S.X-c[S.pc]
    M = np.stack([b(d[:, 0]**2), b(d[:, 0]*d[:, 1]), b(d[:, 0]*d[:, 1]), b(d[:, 1]**2)], 1).reshape(-1, 2, 2); w, U = np.linalg.eigh(M); w = np.maximum(w, 0); return np.sqrt(12*w[:, 0]), np.sqrt(12*w[:, 1]), U[:, :, 1], c
def film(S):
    t, L, e, c = shape(S); cut = np.array([S.leaf[p] in S.arc for p in range(S.npc)]); return S.has & cut & (t < .35*L), S.has & cut & (t >= .35*L), t, L, e, c
def add(S):
    F, O, t, L, e, c = film(S); pick = np.where(F if V['quad'] == 'film' else O if V['quad'] == 'other' else F | O)[0]; num = np.full(S.npc, -1); num[pick] = np.arange(len(pick)); idx = np.where(num[S.pc] >= 0)[0]
    d = S.X[idx]-c[S.pc[idx]]; z = 2*(d*e[S.pc[idx]]).sum(1)/L[S.pc[idx]]; o = np.argsort(S.pc[idx], kind='stable'); idx, z = idx[o], z[o]; cuts = np.flatnonzero(np.diff(S.pc[idx]))+1; I = []; J = []; Q = []; r = 0
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(idx)]):
        if a == b: continue
        k = idx[a:b]; w = np.sqrt(S.W[k]); y = np.column_stack([np.ones(b-a), S.X[k]-S.X[k].mean(0)]); y[:, 1:] /= np.abs(y[:, 1:]).max(0)+1e-300; U = np.linalg.svd(w[:, None]*y, full_matrices=False)[0]
        for n in ((2, 3) if V['cube'] else (2,)):
            f = w*z[a:b]**n; f = f-U@(U.T@f); f = f-U@(U.T@f); s = np.linalg.norm(f)
            if s < 1e-6*np.linalg.norm(w): continue
            U = np.column_stack([U, f/s]); I.append(np.full(b-a, r)); J.append(k); Q.append(w*f/s); r += 1
    if not r: S.extra = 0; return
    R = sp.csr_matrix((np.concatenate(Q), (np.concatenate(I), np.concatenate(J))), (r, len(S.X))); B = 0
    for lo in range(0, len(S.X), pr.LOT):
        q = slice(lo, min(lo+pr.LOT, len(S.X))); G, _, dL = S.funcs(S.X[q], S.a[q], S.pc[q]); B = B+R[:, q]@sp.hstack([G[1], G[2], sp.csr_matrix(dL[:, 0]+dL[:, 3])], 'csr')
    S.B = sp.vstack([S.B, B], 'csr'); m = S.B.shape[0]; S.C = sp.block_diag([S.C, sp.csr_matrix((r, r))], 'csr') if S.C.nnz else sp.csr_matrix((m, m)); S.Ct = sp.csr_matrix((m, m)); S.rows = np.r_[S.rows, np.full(r, 3)]; S.rsc = np.r_[S.rsc, np.ones(r)]; S.extra = r
space0 = present.space
def space(sc, P, h, off, rho=0., old=None, mass=None, dt=None):
    pr.RAMP, pr.TIE = (1., 0) if V['plain'] else (1.25, 1); S = space0(sc, P, h, off, rho, old, mass, dt)
    if V['split']:
        F = film(S)[0]; box = [(S.tree.X[i], S.tree.H[i]) for i in np.unique(S.leaf[F])]; R0 = present.Ratio; present.Ratio = lambda *a: Split(R0(*a), box, V['split'])
        try: S = space0(sc, P, h, off, rho, old, mass, dt)
        finally: present.Ratio = R0
    if V['quad']: add(S)
    return S
def flux(sc, S, u):
    """a film between one long side of body 0 and a wall side parallel to it: flow along the film against the volume the side sweeps, column by column.
    Largest departure from the balance, over the largest flow that passes; places, departures, edges of the cells"""
    W = np.array(sc['wall']['hull'], float); B = np.array(sc['solids'][0]['conv'][0], float) if not sc['solids'][0]['disc'] else None; best = None
    if B is None: return None
    for a, b in zip(B, np.roll(B, -1, 0)):
        for c, d in zip(W, np.roll(W, -1, 0)):
            t = (b-a)/np.hypot(*(b-a)); g = abs((d-c)[0]*t[1]-(d-c)[1]*t[0])/np.hypot(*(d-c)); n = np.array([t[1], -t[0]]); q = (c-a)@n
            if g < 1e-9 and 0 < q < .2 and (best is None or q < best[0]): best = q, a, b, t, n
    if best is None: return None
    q, a, b, t, n = best; L = np.hypot(*(b-a)); x = np.linspace(.03, .97, 471)*L; g, w = np.polynomial.legendre.leggauss(8); y = (g+1)/2; X = (a+x[:, None, None]*t+q*y[None, :, None]*n).reshape(-1, 2); U = present.vel(S, u, X); o = []
    for j in range(3):
        f = ((U[j]@t).reshape(len(x), -1)*w/2).sum(1)*q; r = np.array(sc['solids'][0]['ref']); v = (np.eye(3)[j][0]*n[0]+np.eye(3)[j][1]*n[1])*x if j < 2 else np.array([((a+z/2*t-r)[0]*n[1]-(a+z/2*t-r)[1]*n[0])*z for z in x])
        e = f-v; e = e-np.median(e); o.append([float(np.abs(e).max()/max(np.abs(f).max(), 1e-300)), float(np.abs(e).max()/q), float(np.abs(f).max()/q)])
        if j == 1: keep = [[float('%.4g' % z) for z in x[::3]], [float('%.4g' % z) for z in (e/q)[::3]]]
    lf = S.tree.find(a+x[:, None]*t+.5*q*n); ed = [float('%.4g' % x[k]) for k in np.flatnonzero(np.diff(lf))]; return dict(gap=float(q), column=o, prof=keep, edges=ed, size=[float(S.tree.H[k]) for k in np.unique(lf)])
def rest(sc, h=1., off=(0., 0.), t=0., pts=None):
    S = space(sc, present.pose(sc, t), h, off); R = S.resist(); present.sound(R); U = present.vel(S, S.u, pts); F, O, th, L, e, c = film(S)
    return dict(R=R, u=U, vol=np.abs(present.netvol(S, S.u)).T, warn=False, marks=dict(res=S.res, nfilm=int(F.sum()), nother=int(O.sum()), extra=getattr(S, 'extra', 0), ratio=float(np.median((L/th)[F])) if F.any() else 0., n=S.N+S.B.shape[0], cells=int(len(np.unique(S.leaf[S.has]))), hmin=float(S.tree.H[np.unique(S.leaf[S.has])].min()), flux=flux(sc, S, S.u)))
