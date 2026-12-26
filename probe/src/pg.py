"""Plane flow code `present` with one more term in the energy: C x viscosity x (size of the cell x K)^2 x divergence^2 at every integration point.
K: smooth inverse distance between two walls, from the declared outlines (1 / gap in a film between flat walls). The rows on the pieces stay.
MODE 'gap': as said; 'one': the factor (size x K)^2 replaced by 1 (control). Size of a cell of part strength: squares mixed by its strength."""
import numpy as np, scipy.sparse as sp
import pr, present, att, zpot_kern as kn, zpot
from iface import placed
C = 0.; MODE = 'gap'; space0 = present.space
def inverse(sc, P, h, X):
    """K at the points X of the fluid"""
    S = placed(sc, P); o = np.zeros(len(X)); done = np.zeros(len(X), bool); s0 = np.array([0])
    for bit in zpot.bits(sc):
        G = zpot.pot.Geo(sc, bit, S, h); i = np.flatnonzero(~done); i = i[kn.where(X[i], G.seg, G.circ)]; done[i] = True
        for a in range(0, len(i), 2000): o[i[a:a+2000]] = G.shapes(X[i[a:a+2000]], s0)[3]
    return o, int((~done).sum())
def sizes(S):
    H = S.tree.H; v = S.vl; q = v*H**2
    m = v < 1; q[m] += (1-v[m])*S.t0.H[S.l0[m]]**2; return q[S.a]
def space(sc, P, h, off, rho=0., old=None, mass=None, dt=None):
    S = space0(sc, P, h, off, rho, old, mass, dt); S.Ap = None
    if C == 0: return S
    if MODE == 'gap': K, S.missed = inverse(sc, P, h, S.X); f = C*S.mu*sizes(S)*K**2
    else: S.missed = 0; f = np.full(len(S.X), C*S.mu)
    A = 0; c = sp.csr_matrix
    for lo in range(0, len(S.X), pr.LOT):
        q = slice(lo, min(lo+pr.LOT, len(S.X))); F, _, dL = S.funcs(S.X[q], S.a[q], S.pc[q]); D = sp.hstack([F[1], F[2], c(dL[:, 0]+dL[:, 3])], 'csr'); A = A+D.T@sp.diags(S.W[q]*f[q])@D
    S.Ap = A.tocsr(); S.A = (S.A+S.Ap).tocsr(); S.most = float(f.max()); return S
present.space = space; path = present.path
def rest(sc, h=1., off=(0., 0.), t=0., pts=None):
    keep = []
    def sp_(*a, **k): keep.append(space(*a, **k)); return keep[0]
    present.space = sp_
    try: r = present.rest(sc, h, off, t, pts)
    finally: present.space = space
    S = keep[0]; m = r['marks']; d = np.maximum(np.einsum('ij,ij->j', S.u, S.A@S.u), 1e-300); m['price'] = float((np.einsum('ij,ij->j', S.u, S.Ap@S.u)/d).max()) if S.Ap is not None else 0.; m['most'] = getattr(S, 'most', 0.); m['missed'] = getattr(S, 'missed', 0); m['nnz'] = int(S.A.nnz); m['flux'] = att.flux(sc, S, S.u); return r
