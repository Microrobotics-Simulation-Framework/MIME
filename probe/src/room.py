"""R9GAP room.py (part 2): film.py's two layers plus a ROOM grid, joined by a fade. Stream function, one symmetric positive system.
psi = W * room + layer A + layer B + lifts;  W = w(eta_A) w(eta_B), w from 0 at mid-layer to 1 at the layer's end (C2).
Layer columns keep zero value and slope at their free end, so they need no weight of their own. Parts: PARTS.md P6 to P8."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from film import Body, S5, dS5, coords, hom_rows, lift_rows, quad, landed

def d2S5(s):
    s = np.clip(s, 0, 1); return 60 * s * (1 - s) * (1 - 2 * s)

def bsp(w, h):
    N = np.stack([(1 - w)**3, 3 * w**3 - 6 * w**2 + 4, -3 * w**3 + 3 * w**2 + 3 * w + 1, w**3], 1) / 6
    N1 = np.stack([-3 * (1 - w)**2, 9 * w**2 - 12 * w, -9 * w**2 + 6 * w + 3, 3 * w**2], 1) / 6 / h
    N2 = np.stack([6 * (1 - w), 18 * w - 12, -18 * w + 6, 6 * w], 1) / 6 / h**2
    return N, N1, N2

class Room:
    def __init__(self, half=2.5, n=80):
        self.x0 = -half; self.H = 2 * half / n; self.n = n; self.m = n - 3; self.ndof = self.m**2   # functions 2..n-2 each way: zero on the walls

def room_rows(rm, X, ins, W, gW, HW):
    """P6. strain and gradient rows of W * (room spline) at the points ins."""
    out = []
    for a in (0, 1):
        u = (X[ins, a] - rm.x0) / rm.H; i = np.clip(np.floor(u).astype(int), 0, rm.n - 1); out.append((i,) + bsp(u - i, rm.H))
    (ix, Nx, N1x, N2x), (iy, Ny, N1y, N2y) = out
    P = lambda a, b: a[:, :, None] * b[:, None, :]
    f, fx, fy, fxx, fxy, fyy = P(Nx, Ny), P(N1x, Ny), P(Nx, N1y), P(N2x, Ny), P(N1x, N1y), P(Nx, N2y)
    w = W[ins][:, None, None]; gx_, gy_ = gW[ins, 0][:, None, None], gW[ins, 1][:, None, None]
    hxx, hxy, hyy = (HW[ins, k][:, None, None] for k in range(3))
    Hxx = w * fxx + 2 * gx_ * fx + f * hxx; Hxy = w * fxy + gx_ * fy + gy_ * fx + f * hxy; Hyy = w * fyy + 2 * gy_ * fy + f * hyy
    gx = w * fx + f * gx_; gy = w * fy + f * gy_
    jx = ix[:, None] + np.arange(-1, 3)[None, :]; jy = iy[:, None] + np.arange(-1, 3)[None, :]
    ok = ((jx >= 2) & (jx <= rm.n - 2))[:, :, None] & ((jy >= 2) & (jy <= rm.n - 2))[:, None, :]
    dof = (jx[:, :, None] - 2) * rm.m + (jy[:, None, :] - 2); pt = np.broadcast_to(ins[:, None, None], dof.shape)
    return pt[ok], dof[ok], (Hxx - Hyy)[ok], (2 * Hxy)[ok], gx[ok], gy[ok]

def build(A, B, rm, arm='both', ng=5, ngr=4, band0=0.5):
    """K (viscous) and M (mass, per unit density) on z = [A free | B free | room | C_A, C_B | A: Ux, Uy, w | B: Ux, Uy, w]."""
    bodies = [A, B]; others = [B, A]
    x, w = np.polynomial.legendre.leggauss(ngr); x = (x + 1) / 2 * rm.H; w = w / 2 * rm.H
    c = rm.x0 + (np.arange(rm.n)[:, None] * rm.H + x[None, :]).ravel(); wc = np.tile(w, rm.n)
    XR = np.stack(np.meshgrid(c, c, indexing='ij'), -1).reshape(-1, 2); WR = np.outer(wc, wc).ravel()
    def sig(q):          # P7. weight factor of one body, with first and second derivative by eta
        eta = q['eta']; s = (eta - band0) / (1 - band0); inl = (eta >= 0) & (eta <= 1)
        return (np.where(inl, S5(s), (eta > 1) * 1.0), np.where(inl, dS5(s) / (1 - band0), 0.0), np.where(inl, d2S5(s) / (1 - band0)**2, 0.0))
    sel = np.ones(len(XR), bool)
    for b, o in zip(bodies, others): sel &= sig(coords(b, o, XR))[0] > 0
    XR = XR[sel]; WR = WR[sel]
    pts = [quad(b, o, ng) for b, o in zip(bodies, others)] + [(XR, WR)]
    X = np.vstack([p[0] for p in pts]); W0 = np.concatenate([p[1] for p in pts]); npts = len(X)
    own = np.concatenate([np.full(len(p[0]), k) for k, p in enumerate(pts)])
    qs = [coords(b, o, X) for b, o in zip(bodies, others)]
    inl = [(q['eta'] >= 0) & (q['eta'] <= 1) for q in qs]
    g = [np.where(i, 1 - S5(q['eta']), 0.0) for q, i in zip(qs, inl)]
    (sa, sa1, sa2), (sb, sb1, sb2) = sig(qs[0]), sig(qs[1]); o_ = qs[0]['outer']
    ga, gb, Ha, Hb = qs[0]['ge'], qs[1]['ge'], qs[0]['He'], qs[1]['He']
    W = sa * sb; gW = (sb * sa1)[:, None] * ga + (sa * sb1)[:, None] * gb
    HW = sb[:, None] * (sa2[:, None] * o_(ga, ga) + sa1[:, None] * Ha) + sa[:, None] * (sb2[:, None] * o_(gb, gb) + sb1[:, None] * Hb) + (sa1 * sb1)[:, None] * 2 * o_(ga, gb)
    tot = g[0] + g[1] + W; Wm = W0 * np.choose(own, [g[0], g[1], W]) / np.where(tot > 0, tot, 1.0)     # P8 area shares
    off = [0, A.nth * A.nf]; offr = off[1] + B.nth * B.nf; nh = offr + rm.ndof; nz = nh + 8
    rows, cols, vals = [], [], []
    def add(p, d, e1, e2, gx, gy):
        rows.extend([4 * p, 4 * p + 1, 4 * p + 2, 4 * p + 3]); cols.extend([d] * 4); vals.extend([e1, e2, gx, gy])
    for k, (b, q) in enumerate(zip(bodies, qs)):
        ins = np.nonzero(inl[k])[0]; p, d, e1, e2, gx, gy = hom_rows(b, q, ins); add(p, d + off[k], e1, e2, gx, gy)
        lr = lift_rows(b, q, ins, npts, False)
        for m, col in enumerate([nh + 2 + 3 * k, nh + 3 + 3 * k, nh + 4 + 3 * k, nh + k]):
            r = np.nonzero(lr[:, m])[0]; rows.append(r); cols.append(np.full(len(r), col)); vals.append(lr[r, m])
    ins = np.nonzero(W > 0)[0]; p, d, e1, e2, gx, gy = room_rows(rm, X, ins, W, gW, HW); add(p, d + offr, e1, e2, gx, gy)
    E = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(4 * npts, nz))
    wk = (Wm[:, None] * np.array([1., 1, 0, 0])[None, :]).ravel(); wm = (Wm[:, None] * np.array([0., 0, 1, 1])[None, :]).ravel()
    K = (E.T.multiply(wk) @ E).tocsr(); M = (E.T.multiply(wm) @ E).tocsr()
    keep = np.ones(nz, bool)
    for k, (b, o) in enumerate(zip(bodies, others)):
        if arm == ('ownB', 'ownA')[k]: keep[off[k]:off[k] + b.nth * b.nf] = ~np.repeat(landed(b, o), b.nf)
    dg = K.diagonal(); keep &= dg > 1e-12 * dg.max(); keep[nh + 2:] = False
    return dict(K=K, M=M, free=np.nonzero(keep)[0], lift=np.arange(nh + 2, nz), nz=nz, npts=npts, nroom=int((dg[offr:nh] > 1e-12 * dg.max()).sum()),
                w3=float((Wm * (g[0] > 0) * (g[1] > 0) * (W > 0)).sum()), area=float(Wm.sum()))

def rest(S, smass=0.0, want=()):
    """6 x 6 resistance for [A: Ux, Uy, w; B: Ux, Uy, w]; optional condition number and conjugate-gradient steps."""
    T = (S['K'] + smass * S['M']).tocsc(); f = S['free']; l = S['lift']
    Kff = T[f][:, f].tocsc(); Kfl = T[f][:, l].toarray(); lu = spl.splu(Kff); c = lu.solve(-Kfl)
    out = dict(R=T[l][:, l].toarray() + Kfl.T @ c, n=len(f))
    if 'cond' in want:
        d = 1 / np.sqrt(Kff.diagonal()); Ks = sp.diags(d) @ Kff @ sp.diags(d)
        hi = spl.eigsh(Ks, k=1, which='LA', return_eigenvectors=False, tol=1e-4)[0]
        lo = spl.eigsh(Ks.tocsc(), k=1, sigma=0, which='LM', return_eigenvectors=False, tol=1e-4)[0]; out['cond'] = hi / lo
    if 'cg' in want:
        it = [0]
        def cb(x): it[0] += 1
        x, info = spl.cg(Kff, -Kfl[:, 0], M=sp.diags(1 / Kff.diagonal()), rtol=1e-8, maxiter=30000, callback=cb); out['cg'] = it[0]
    return out

def scene(g, s, ang, off=(0., 0.), turnB=0.0, **kw):
    """two discs, B passing A along a line at angle ang to the room's grid; s = place along the line, 0 = closest."""
    t = np.array([np.cos(ang), np.sin(ang)]); n = np.array([-t[1], t[0]]); d = (2 + g) * n + s * t
    return Body(-d / 2 + np.array(off), 0.0, **kw), Body(d / 2 + np.array(off), turnB, **kw), t, n

def frame(R, t, n):
    """resistance in the pair's frame: per body [along the line, across it (approach), turning]."""
    Q = np.zeros((6, 6))
    for k in (0, 3): Q[k:k + 2, k] = t; Q[k:k + 2, k + 1] = n; Q[k + 2, k + 2] = 1
    return Q.T @ R @ Q

if __name__ == '__main__':
    import sys, time
    kw = dict(nth=128, neta=4, L=.25, delta=.4)
    for g in (.1, .001):
        for arm in ('both', 'ownA'):
            t0 = time.time(); A, B, t, n = scene(g, 0., np.pi / 4, **kw); S = build(A, B, Room(), arm); t1 = time.time()
            o = rest(S, want=('cond', 'cg')); Rf = frame(o['R'], t, n)
            print('g', g, arm, 'n', o['n'], 'room fns', S['nroom'], 'pts', S['npts'], 'area', S['area'], '3-way area', S['w3'], 'build %.1f solve %.1f' % (t1 - t0, time.time() - t1))
            print('   push slide/approach/turn', np.diag(Rf)[:3], 'hold', Rf[3, 0], Rf[4, 1], Rf[5, 2], 'asym', np.abs(o['R'] - o['R'].T).max() / np.abs(o['R']).max(), 'cond %.2e cg %d' % (o['cond'], o['cg']), flush=True)
