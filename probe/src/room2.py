"""R9GAP room2.py (part 2, form F2): room grid + two fitted layers joined by a true split of one. Stream function, one symmetric positive system.
psi = wA wB * room + vA * (layer A + A's rigid data + constant) + vB * (the same for B);  vA = (1 - wA)(1 + wB)/2, vB = (1 - wB)(1 + wA)/2.
w(eta) rises C2 from 0 at mid-column to 1 at the column's end; columns are shortened onto the partner (film.py P2). Area shares are the same weights."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from film import Body, S5, dS5, coords, quad
from room import d2S5, bsp, Room, rest, scene, frame

def mul(a, b):
    return (a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[0] * b[2] + a[2] * b[0], a[0] * b[3] + 2 * a[1] * b[1] + a[3] * b[0],
            a[0] * b[4] + a[1] * b[2] + a[2] * b[1] + a[4] * b[0], a[0] * b[5] + 2 * a[2] * b[2] + a[5] * b[0])
def lin(c, s, a): return (c + s * a[0],) + tuple(s * x for x in a[1:])
def rows4(j): return j[3] - j[5], 2 * j[4], j[1], j[2]           # strain (2) and gradient (2)
def at(j, ins, ex): return tuple(x[ins][(slice(None),) + (None,) * ex] for x in j)

def wjet(q, band0):
    eta = q['eta']; s = (eta - band0) / (1 - band0); inl = (eta >= 0) & (eta <= 1); ge = q['ge']; He = q['He']
    v = np.where(inl, S5(s), (eta > 1) * 1.0); d1 = np.where(inl, dS5(s) / (1 - band0), 0.0); d2 = np.where(inl, d2S5(s) / (1 - band0)**2, 0.0)
    return (v, d1 * ge[:, 0], d1 * ge[:, 1], d2 * ge[:, 0]**2 + d1 * He[:, 0], d2 * ge[:, 0] * ge[:, 1] + d1 * He[:, 1], d2 * ge[:, 1]**2 + d1 * He[:, 2])

def layer_jet(b, q, ins):
    th = q['th'][ins]; eta = np.clip(q['eta'][ins], 0, 1); h = 2 * np.pi / b.nth
    u = th / h; i0 = np.minimum(np.floor(u).astype(int), b.nth - 1); N, N1, N2 = bsp(u - i0, h)
    M = b.spl(eta)[:, b.free]; M1 = b.spl(eta, 1)[:, b.free]; M2 = b.spl(eta, 2)[:, b.free]
    gt = q['gt'][ins]; ge = q['ge'][ins]; Ht = q['Ht'][ins]; He = q['He'][ins]
    P = lambda a, c: a[:, :, None] * c[:, None, :]; E = lambda a: a[:, None, None]
    f, ft, fe, ftt, fte, fee = P(N, M), P(N1, M), P(N, M1), P(N2, M), P(N1, M1), P(N, M2)
    jet = (f, ft * E(gt[:, 0]) + fe * E(ge[:, 0]), ft * E(gt[:, 1]) + fe * E(ge[:, 1]),
           ftt * E(gt[:, 0]**2) + 2 * fte * E(gt[:, 0] * ge[:, 0]) + fee * E(ge[:, 0]**2) + ft * E(Ht[:, 0]) + fe * E(He[:, 0]),
           ftt * E(gt[:, 0] * gt[:, 1]) + fte * E(gt[:, 0] * ge[:, 1] + gt[:, 1] * ge[:, 0]) + fee * E(ge[:, 0] * ge[:, 1]) + ft * E(Ht[:, 1]) + fe * E(He[:, 1]),
           ftt * E(gt[:, 1]**2) + 2 * fte * E(gt[:, 1] * ge[:, 1]) + fee * E(ge[:, 1]**2) + ft * E(Ht[:, 2]) + fe * E(He[:, 2]))
    dof = np.mod(i0[:, None] + np.arange(-1, 3)[None, :], b.nth)[:, :, None] * b.nf + np.arange(b.nf)[None, None, :]
    return jet, dof

def room_jet(rm, X, ins):
    o = []
    for a in (0, 1):
        u = (X[ins, a] - rm.x0) / rm.H; i = np.clip(np.floor(u).astype(int), 0, rm.n - 1); o.append((i,) + bsp(u - i, rm.H))
    (ix, Nx, N1x, N2x), (iy, Ny, N1y, N2y) = o; P = lambda a, c: a[:, :, None] * c[:, None, :]
    jx = ix[:, None] + np.arange(-1, 3)[None, :]; jy = iy[:, None] + np.arange(-1, 3)[None, :]
    ok = ((jx >= 2) & (jx <= rm.n - 2))[:, :, None] & ((jy >= 2) & (jy <= rm.n - 2))[:, None, :]
    return (P(Nx, Ny), P(N1x, Ny), P(Nx, N1y), P(N2x, Ny), P(N1x, N1y), P(Nx, N2y)), (jx[:, :, None] - 2) * rm.m + (jy[:, None, :] - 2), ok

def build(A, B, rm, ng=5, ngr=4, band0=0.5, drop=()):
    """K (viscous) and M (mass per unit density) on z = [A free | B free | room | C_A, C_B | A: Ux, Uy, w | B: Ux, Uy, w]. drop: planted fault, dofs removed."""
    bodies = [A, B]; others = [B, A]
    for b in bodies: b.free = np.arange(2, b.nb); b.nf = len(b.free)
    x, w = np.polynomial.legendre.leggauss(ngr); x = (x + 1) / 2 * rm.H; w = w / 2 * rm.H
    c = rm.x0 + (np.arange(rm.n)[:, None] * rm.H + x[None, :]).ravel(); wc = np.tile(w, rm.n)
    XR = np.stack(np.meshgrid(c, c, indexing='ij'), -1).reshape(-1, 2); WR = np.outer(wc, wc).ravel()
    sel = np.ones(len(XR), bool)
    for b, o in zip(bodies, others): sel &= wjet(coords(b, o, XR), band0)[0] > 0
    pts = [quad(b, o, ng) for b, o in zip(bodies, others)] + [(XR[sel], WR[sel])]
    X = np.vstack([p[0] for p in pts]); W0 = np.concatenate([p[1] for p in pts]); npts = len(X)
    own = np.concatenate([np.full(len(p[0]), k) for k, p in enumerate(pts)])
    qs = [coords(b, o, X) for b, o in zip(bodies, others)]
    inl = [(q['eta'] >= 0) & (q['eta'] <= 1) for q in qs]
    wa, wb = wjet(qs[0], band0), wjet(qs[1], band0)
    WRj = mul(wa, wb); vj = [lin(0, .5, mul(lin(1, -1, wa), lin(1, 1, wb))), lin(0, .5, mul(lin(1, -1, wb), lin(1, 1, wa)))]
    share = [np.where(inl[0], vj[0][0], 0.0), np.where(inl[1], vj[1][0], 0.0), WRj[0]]
    Wm = W0 * np.choose(own, share)                                                    # the three shares sum to one in the fluid
    off = [0, A.nth * A.nf]; offr = off[1] + B.nth * B.nf; nh = offr + rm.ndof; nz = nh + 8
    rows, cols, vals = [], [], []
    def add(p, d, j, ok=None):
        r = rows4(j)
        for k in range(4):
            rows.append((4 * p + k)[ok] if ok is not None else (4 * p + k).ravel()); cols.append(d[ok] if ok is not None else d.ravel())
            vals.append(r[k][ok] if ok is not None else r[k].ravel())
    for k, (b, q) in enumerate(zip(bodies, qs)):
        ins = np.nonzero(inl[k])[0]; fj, dof = layer_jet(b, q, ins)
        add(np.broadcast_to(ins[:, None, None], dof.shape), dof + off[k], mul(at(vj[k], ins, 2), fj))
        sx = q['sx'][ins]; sy = q['sy'][ins]; z = np.zeros(len(ins)); o1 = z + 1
        for col, rj in ((nh + 2 + 3 * k, (sy, z, o1, z, z, z)), (nh + 3 + 3 * k, (-sx, -o1, z, z, z, z)),
                        (nh + 4 + 3 * k, (-(sx * sx + sy * sy) / 2, -sx, -sy, -o1, z, -o1)), (nh + k, (o1, z, z, z, z, z))):
            add(ins, np.full(len(ins), col), mul(at(vj[k], ins, 0), rj))
    ins = np.nonzero(WRj[0] > 0)[0]; fj, dof, ok = room_jet(rm, X, ins)
    add(np.broadcast_to(ins[:, None, None], dof.shape), dof + offr, mul(at(WRj, ins, 2), fj), ok)
    E = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(4 * npts, nz))
    wk = (Wm[:, None] * np.array([1., 1, 0, 0])[None, :]).ravel(); wm = (Wm[:, None] * np.array([0., 0, 1, 1])[None, :]).ravel()
    K = (E.T.multiply(wk) @ E).tocsr(); M = (E.T.multiply(wm) @ E).tocsr()
    dg = K.diagonal(); keep = dg > 1e-12 * dg.max(); keep[nh + 2:] = False; keep[list(drop)] = False
    inside = (qs[0]['eta'] >= 0) & (qs[1]['eta'] >= 0)
    return dict(K=K, M=M, free=np.nonzero(keep)[0], lift=np.arange(nh + 2, nz), nz=nz, nh=nh, off=off, offr=offr, npts=npts, nroom=int(keep[offr:nh].sum()),
                w3=float((W0 * (share[0] > 0) * (share[1] > 0) * (share[2] > 0) * (own == 2)).sum()), area=float(Wm.sum()),
                sumerr=float(np.abs(share[0] + share[1] + share[2] - 1)[inside].max()))

if __name__ == '__main__':
    import time
    kw = dict(nth=128, neta=4, L=.25, delta=.4)
    for g in (.1, .001):
        t0 = time.time(); A, B, t, n = scene(g, 0., np.pi / 4, **kw); S = build(A, B, Room()); t1 = time.time()
        o = rest(S, want=('cond', 'cg')); Rf = frame(o['R'], t, n)
        print('g', g, 'n', o['n'], 'room fns', S['nroom'], 'pts', S['npts'], 'area', S['area'], '(exact %.6f)' % (25 - 2 * np.pi), '3-way area', S['w3'], 'weights sum err', S['sumerr'], 'build %.1f solve %.1f' % (t1 - t0, time.time() - t1))
        print('   push slide/approach/turn', np.diag(Rf)[:3], 'hold', Rf[3, 0], Rf[4, 1], Rf[5, 2], 'asym', np.abs(o['R'] - o['R'].T).max() / np.abs(o['R']).max(), 'cond %.2e cg %d' % (o['cond'], o['cg']), flush=True)
