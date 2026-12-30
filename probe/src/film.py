"""R9GAP film.py: two rigid discs, each with its own fitted polar grid, 2-D Stokes at rest as a stream function.
One energy  mu * integral[(psi_xx - psi_yy)^2 + 4 psi_xy^2], one symmetric positive system, velocity = curl(psi).
Each body's columns are shortened onto the partner (zero value and slope at the column's end). No room grid: the
layers' free rims are no-slip, so the union of the layers is a closed vessel.
Parts (see PARTS.md): P1 polar cubic B-spline layer; P2 column shortening; P3 lift of body data; P4 measure split; P5 owner rule (arms only)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.interpolate import BSpline

def S5(s):
    s = np.clip(s, 0, 1); return s**3 * (10 - 15 * s + 6 * s * s)
def dS5(s):
    s = np.clip(s, 0, 1); return 30 * s * s * (1 - s)**2
def G5(s):
    s = np.clip(s, 0, 1); return s**4 * (2.5 - 3 * s + s * s)

class Body:
    def __init__(self, c, alpha=0.0, nth=128, neta=4, L=0.5, delta=0.2, a=1.0):
        self.c = np.asarray(c, float); self.alpha = alpha; self.nth = nth; self.neta = neta
        self.L = L; self.delta = delta; self.a = a
        self.kn = np.r_[[0.] * 3, np.linspace(0, 1, neta + 1), [1.] * 3]
        self.nb = neta + 3; self.free = np.arange(2, self.nb - 2); self.nf = len(self.free)
        self.spl = BSpline(self.kn, np.eye(self.nb), 3)

def ell(b, o, phi):
    """P2. column length of body b at world angle phi, shortened onto disc o; with d/dphi, d2/dphi2 and t = d/L."""
    D = o.c - b.c; bb = D[0] * np.cos(phi) + D[1] * np.sin(phi); bp = -D[0] * np.sin(phi) + D[1] * np.cos(phi)
    m = D @ D - o.a**2; disc = bb * bb - m; hit = (disc > 1e-12) & (bb > 0)
    S = np.sqrt(np.where(hit, disc, 1.0))
    d = bb - S - b.a; d1 = bp - bb * bp / S; d2 = -bb - ((bp * bp - bb * bb) / S - bb * bb * bp * bp / S**3)
    t = np.where(hit, d / b.L, 9.0); de = b.delta
    s = (t - 1 + de) / (2 * de)
    f = np.where(s <= 0, t, np.where(s >= 1, 1.0, t - 2 * de * G5(s)))
    f1 = np.where(s <= 0, 1.0, np.where(s >= 1, 0.0, 1 - S5(s)))
    f2 = np.where((s > 0) & (s < 1), -dS5(s) / (2 * de), 0.0)
    return b.L * f, f1 * d1, f2 * d1 * d1 / b.L + f1 * d2, t

def coords(b, o, X):
    """theta (body frame), eta, and first and second derivatives by place. Hessians as (xx, xy, yy)."""
    sx = X[:, 0] - b.c[0]; sy = X[:, 1] - b.c[1]; r2 = sx * sx + sy * sy; r = np.sqrt(r2)
    phi = np.arctan2(sy, sx); l, l1, l2, t = ell(b, o, phi)
    gp = np.stack([-sy, sx], 1) / r2[:, None]
    Hp = np.stack([2 * sx * sy, sy * sy - sx * sx, -2 * sx * sy], 1) / (r2 * r2)[:, None]
    gr = np.stack([sx, sy], 1) / r[:, None]
    Hr = np.stack([sy * sy, -sx * sy, sx * sx], 1) / (r2 * r)[:, None]
    q = r - b.a; eta = q / l
    ge = gr / l[:, None] - (q * l1 / l**2)[:, None] * gp
    def outer(u, v): return np.stack([u[:, 0] * v[:, 0], 0.5 * (u[:, 0] * v[:, 1] + u[:, 1] * v[:, 0]), u[:, 1] * v[:, 1]], 1)
    He = Hr / l[:, None] - (2 * l1 / l**2)[:, None] * outer(gr, gp) \
        - (q * (l2 / l**2 - 2 * l1**2 / l**3))[:, None] * outer(gp, gp) - (q * l1 / l**2)[:, None] * Hp
    return dict(th=np.mod(phi - b.alpha, 2 * np.pi), eta=eta, gt=gp, Ht=Hp, ge=ge, He=He, sx=sx, sy=sy, t=t, outer=outer)

def strain(H): return np.stack([H[:, 0] - H[:, 2], 2 * H[:, 1]], 1)      # (psi_xx - psi_yy, 2 psi_xy)

def hom_rows(b, q, ins):
    """P1. strain rows of the body's free functions at the points 'ins'. Returns (pt index, dof index, 2 values) flattened."""
    th = q['th'][ins]; eta = np.clip(q['eta'][ins], 0, 1); h = 2 * np.pi / b.nth
    u = th / h; i0 = np.minimum(np.floor(u).astype(int), b.nth - 1); w = u - i0
    N = np.stack([(1 - w)**3, 3 * w**3 - 6 * w**2 + 4, -3 * w**3 + 3 * w**2 + 3 * w + 1, w**3], 1) / 6
    N1 = np.stack([-3 * (1 - w)**2, 9 * w**2 - 12 * w, -9 * w**2 + 6 * w + 3, 3 * w**2], 1) / 6 / h
    N2 = np.stack([6 * (1 - w), 18 * w - 12, -18 * w + 6, 6 * w], 1) / 6 / h**2
    M = b.spl(eta)[:, b.free]; M1 = b.spl(eta, 1)[:, b.free]; M2 = b.spl(eta, 2)[:, b.free]
    gt = q['gt'][ins]; ge = q['ge'][ins]; Ht = q['Ht'][ins]; He = q['He'][ins]; o = q['outer']
    Ott = o(gt, gt); Ote = 2 * o(gt, ge); Oee = o(ge, ge)
    # H[p, i, j, comp]
    H = (N2[:, :, None, None] * M[:, None, :, None]) * Ott[:, None, None, :] + (N1[:, :, None, None] * M1[:, None, :, None]) * Ote[:, None, None, :] \
        + (N[:, :, None, None] * M2[:, None, :, None]) * Oee[:, None, None, :] + (N1[:, :, None, None] * M[:, None, :, None]) * Ht[:, None, None, :] \
        + (N[:, :, None, None] * M1[:, None, :, None]) * He[:, None, None, :]
    e1 = H[..., 0] - H[..., 2]; e2 = 2 * H[..., 1]
    NM1 = N1[:, :, None] * M[:, None, :]; NM2 = N[:, :, None] * M1[:, None, :]
    gx = NM1 * gt[:, 0, None, None] + NM2 * ge[:, 0, None, None]; gy = NM1 * gt[:, 1, None, None] + NM2 * ge[:, 1, None, None]
    ith = np.mod(i0[:, None] + np.arange(-1, 3)[None, :], b.nth)
    dof = ith[:, :, None] * b.nf + np.arange(b.nf)[None, None, :]
    pt = np.broadcast_to(ins[:, None, None], dof.shape)
    return pt.ravel(), dof.ravel(), e1.ravel(), e2.ravel(), gx.ravel(), gy.ravel()

def lift_rows(b, q, ins, npts, poor):
    """P3. strain rows of [Ux, Uy, omega, const] of the body, times the cubic chi(eta)."""
    eta = np.clip(q['eta'][ins], 0, 1); z = np.minimum(2 * eta, 1) if poor else eta; k = 2.0 if poor else 1.0
    chi = 1 - 3 * z**2 + 2 * z**3; c1 = (-6 * z + 6 * z**2) * k; c2 = (-6 + 12 * z) * k * k
    if poor: c1 = np.where(eta >= .5, 0, c1); c2 = np.where(eta >= .5, 0, c2)
    ge = q['ge'][ins]; He = q['He'][ins]; o = q['outer']; sx = q['sx'][ins]; sy = q['sy'][ins]; n = len(ins)
    one = np.ones(n); zero = np.zeros(n)
    cases = [(sy, np.stack([zero, one], 1), np.zeros((n, 3))), (-sx, np.stack([-one, zero], 1), np.zeros((n, 3))),
             (-(sx * sx + sy * sy) / 2, np.stack([-sx, -sy], 1), np.stack([-one, zero, -one], 1)), (one, np.zeros((n, 2)), np.zeros((n, 3)))]
    out = np.zeros((4 * npts, 4))
    for m, (p0, g0, H0) in enumerate(cases):
        H = chi[:, None] * H0 + c1[:, None] * 2 * o(g0, ge) + p0[:, None] * (c2[:, None] * o(ge, ge) + c1[:, None] * He)
        e = strain(H); out[4 * ins, m] = e[:, 0]; out[4 * ins + 1, m] = e[:, 1]
        gr = chi[:, None] * g0 + (p0 * c1)[:, None] * ge; out[4 * ins + 2, m] = gr[:, 0]; out[4 * ins + 3, m] = gr[:, 1]
    return out

def quad(b, o, ng):
    """fixed table of points in (theta, eta) per cell, placed through the shortened columns."""
    x, w = np.polynomial.legendre.leggauss(ng); x = (x + 1) / 2; w = w / 2
    h = 2 * np.pi / b.nth; th = ((np.arange(b.nth)[:, None] + x[None, :]) * h).ravel(); wt = np.tile(w * h, b.nth)
    et = ((np.arange(b.neta)[:, None] + x[None, :]) / b.neta).ravel(); we = np.tile(w / b.neta, b.neta)
    TH, ET = np.meshgrid(th, et, indexing='ij'); W = np.outer(wt, we).ravel(); TH = TH.ravel(); ET = ET.ravel()
    phi = TH + b.alpha; l = ell(b, o, phi)[0]; r = b.a + ET * l
    return np.stack([b.c[0] + r * np.cos(phi), b.c[1] + r * np.sin(phi)], 1), W * r * l

def landed(b, o):
    """P5 (arms only). True for theta-functions whose whole support lies on fully shortened columns."""
    h = 2 * np.pi / b.nth; s = np.linspace(-2, 2, 17)
    phi = (np.arange(b.nth)[:, None] + s[None, :]) * h + b.alpha
    return (ell(b, o, phi.ravel())[3].reshape(phi.shape) <= 1 - b.delta).all(1)

def solve(A, B, arm='both', poor=False, ng=5, want=('R',), mu=1.0, smass=0.0):
    """arm: both | ownA | ownB | none.  Returns dict with the 6x6 resistance matrix R for [A: Ux, Uy, w; B: Ux, Uy, w]."""
    bodies = [A, B]; others = [B, A]
    pts = [quad(b, o, ng) for b, o in zip(bodies, others)]
    X = np.vstack([p[0] for p in pts]); W0 = np.concatenate([p[1] for p in pts]); npts = len(X)
    own = np.concatenate([np.full(len(p[0]), k) for k, p in enumerate(pts)])
    qs = [coords(b, o, X) for b, o in zip(bodies, others)]
    inl = [(q['eta'] >= 0) & (q['eta'] <= 1) for q in qs]
    g = [np.where(i, 1 - S5(q['eta']), 0.0) for q, i in zip(qs, inl)]                    # P4 measure split
    Wm = W0 * np.where(own == 0, g[0], g[1]) / (g[0] + g[1])
    off = [0, A.nth * A.nf]; nh = off[1] + B.nth * B.nf; ndof = nh + 2
    rows, cols, vals = [], [], []; EL = np.zeros((4 * npts, 6)); EC = np.zeros((4 * npts, 2))
    for k, (b, q) in enumerate(zip(bodies, qs)):
        ins = np.nonzero(inl[k])[0]
        p, d, e1, e2, gx, gy = hom_rows(b, q, ins)
        rows += [4 * p, 4 * p + 1, 4 * p + 2, 4 * p + 3]; cols += [d + off[k]] * 4; vals += [e1, e2, gx, gy]
        lr = lift_rows(b, q, ins, npts, poor); EL[:, 3 * k:3 * k + 3] = lr[:, :3]; EC[:, k] = lr[:, 3]
    E = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(4 * npts, nh))
    E = sp.hstack([E, sp.csr_matrix(EC)]).tocsr()
    keep = np.ones(ndof, bool)
    for k, (b, o) in enumerate(zip(bodies, others)):
        if arm == 'none' or arm == ('ownB', 'ownA')[k]:
            keep[off[k]:off[k] + b.nth * b.nf] = ~np.repeat(landed(b, o), b.nf)
    E = E[:, np.nonzero(keep)[0]]
    W2 = (Wm[:, None] * np.array([mu, mu, smass, smass])[None, :]).ravel()   # smass = density / step: one step from rest
    EW = E.T.multiply(W2).tocsr()
    K = (EW @ E).tocsc(); F = -(EW @ EL)
    out = dict(n=K.shape[0], npts=npts, area=Wm.sum())
    lu = spl.splu(K); c = lu.solve(F); T = EL + E @ c
    out['R'] = T.T @ (W2[:, None] * T); out['R0'] = EL.T @ (W2[:, None] * EL)
    if 'cond' in want:
        d = 1 / np.sqrt(K.diagonal()); Ks = (K.multiply(d[:, None]).multiply(d[None, :])).toarray()
        ev = np.linalg.eigvalsh(Ks); out['cond'] = ev[-1] / max(ev[0], 1e-300); out['emin'] = ev[0]
        out['nsmall'] = int((ev < 1e-8 * ev[-1]).sum())
    if 'cg' in want:
        d = 1 / K.diagonal(); it = [0]
        def cb(x): it[0] += 1
        x, info = spl.cg(K, F[:, 0], M=sp.diags(d), rtol=1e-8, maxiter=40000, callback=cb)
        out['cg'] = it[0]; out['cgerr'] = np.linalg.norm(x - c[:, 0]) / np.linalg.norm(c[:, 0])
    return out

def pair(g, s=0.0, betaB=0.0, **kw):
    """disc A at the origin, disc B with its centre at (s, 2 + g): the line of centres is along y when s = 0."""
    return Body([0, 0], 0.0, **kw), Body([s, 2 + g], betaB, **kw)

def loads(R):
    """squeeze (approach along y), shear (slide along x), counter-turn: energies of unit relative motions."""
    v = np.zeros((3, 6)); v[0, 1] = .5; v[0, 4] = -.5; v[1, 0] = .5; v[1, 3] = -.5; v[2, 2] = .5; v[2, 5] = .5
    return np.array([x @ R @ x for x in v])

if __name__ == '__main__':
    import sys
    for g in (.1, .01, .001):
        for arm in ('both', 'ownA', 'ownB', 'none'):
            A, B = pair(g, nth=int(sys.argv[1]) if len(sys.argv) > 1 else 128)
            o = solve(A, B, arm, want=('R', 'cond', 'cg'))
            print(g, arm, o['n'], 'loads', loads(o['R']), 'lub', 1.5 * np.pi * g**-1.5, 'cond %.2e' % o['cond'], 'cg', o['cg'], flush=True)
