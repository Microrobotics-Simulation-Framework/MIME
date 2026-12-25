"""lev2 with two other rates for the entering rows: 'blk' uses the give of the cell's own inner functions (all other functions held): a block a cell, no solve.
Leaving detail: 'blk' uses the detail's own whole mass matrix instead of its diagonal."""
from lev2 import *
import lev2
FORMS.update({'flxflat': ('flat', 1.), 'flxc1': ('c1', 1.), 'flxlin': ('lin', 1.), 'blkflat': ('flat', 1.), 'blkc1': ('c1', 1.), 'blklin': ('lin', 1.)})

def local_give(Me, Be, nh, inner):
    """give of the soft rows (after the first nh) by the functions `inner` of one cell, hard rows held"""
    M = Me[np.ix_(inner, inner)]; H = Be[:nh][:, inner]; S = Be[nh:][:, inner]; Mi = np.linalg.inv(M); G = H@Mi@H.T
    P = Mi-Mi@H.T@np.linalg.pinv(G, rcond=1e-10)@H@Mi; return S@P@S.T

def flux_detail(Be):
    """T with u - Pi u = T u, Pi u the coarse field that keeps the flux of every edge and the parent's rows: a local rule"""
    l = lambda i, j: 5*i+j; T = np.zeros((50, 50)); dd = [l(i, j) for i in range(5) for j in range(5) if i % 2 or j % 2]
    for a in (0, 25):
        for j in dd: T[a+j, a+j] = 1
        for e in (0, 4):
            for o in (1, 3): T[a+l(e, 2), a+l(e, o)] -= .5; T[a+l(2, e), a+l(o, e)] -= .5
    c = [12, 37]; T[c] = -np.linalg.solve(Be[1:3][:, c], Be[1:3]@T); return T

class Rig3(Rig):
    blk = False; flx = False; side = 'both'
    def strength(s, X, Rp, Wd, kind):
        dx = s.ci+.5-X[0]
        if s.side == 'in': dx = np.maximum(dx, 0)      # cells behind stay split: only entering events
        if s.side == 'out': dx = np.minimum(dx, 0)     # cells ahead are split from the start: only leaving events
        q = (Rp+Wd-np.hypot(dx, s.cj+.5-X[1]))/Wd; return ramp(q, kind), coramp(q, kind)
    def __init__(s, **k):
        super().__init__(**k); i = [5*a+b for a in (1, 2, 3) for b in (1, 2, 3)]; s.Sl = local_give(s.Me, s.Be, 3, i+[25+j for j in i])
        s.le, s.lV = np.linalg.eigh(s.Sl)
        d = np.array([a % 2 == 1 or b % 2 == 1 for a in range(5) for b in range(5)]); s.md = s.m*np.outer(d, d); np.fill_diagonal(s.md, 0)
        s.mdg = np.bincount(s.pos[:, :25, :25].ravel(), np.tile(s.md.ravel(), s.nc), s.nz+1)[:-1]+np.bincount(s.pos[:, 25:50, 25:50].ravel(), np.tile(s.md.ravel(), s.nc), s.nz+1)[:-1]
        T = flux_detail(s.Be); De = T.T@s.Me@T; s.fdg = De[np.arange(50), np.arange(50)]; Z = np.zeros((62, 62)); Z[:50, :50] = De
        s.mfx = np.bincount(s.pos.ravel(), np.broadcast_to(Z, (s.nc, 62, 62)).ravel(), s.nz+1)[:-1]
    def step(s, u, X, U, dt, thn, con, tho, coo, rate=1., coef=False):
        s.args = (dt, thn, con, tho) if s.blk else None
        return super().step(u, X, U, dt, thn, con, tho, coo, 0. if s.blk else rate, coef)
    def solve(s, data, rhs):
        if s.args is not None:
            dt, thn, con, tho = s.args; up = np.maximum(np.where(thn > 0, 1-tho/np.where(thn > 0, thn, 1), 0.), 0)
            v = con[:, None]*(1/(s.nu+up[:, None]/dt/s.le)-1/s.nu); C = np.einsum('ik,ck,jk->cij', s.lV, v, s.lV)     # replaces the 1/nu part
            data = data-np.bincount(s.pos[:, 53:, 53:].ravel(), C.ravel(), s.nz+1)[:-1]
            # leaving detail: d^T M_dd d (old/new - 1), symmetric in the two strengths: root of each function's factor
            tn, to = s.nodeth(thn), s.nodeth(tho); k = np.maximum(to-tn, 0)/dt; q = np.concatenate([np.sqrt(k), np.zeros(12*s.nc)])
            
            if s.flx: data = data+s.mfx*q[s.row]*q[s.ix]
            else: data = data+s.mdg*q[s.row]*q[s.ix]; data[s.dg[:s.nf]] += k*s.mjj
        return super().solve(data, rhs)

