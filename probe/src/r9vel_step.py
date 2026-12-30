"""One implicit step of the slow-flow equations with a disc held on its own ring over the room (FADE), against the exact field.
al2 u - lap u + grad p = 0, div u = 0; speed (1,0) on the disc r=1; outer walls carry the exact field. al2 = density R^2/(viscosity step)."""
import sys, time, json; import numpy as np
from scipy.special import k0e, k1e, k0, k1
from r9vel_core import *

def exact(al2, x, y, x0=0, y0=0):
    dx, dy = x-x0, y-y0; r = np.hypot(dx, dy); c, sn = dx/r, dy/r
    if al2 == 0: f, g = 1/r+2*r*np.log(r), -1/r**2+2*np.log(r)+2
    else:
        a = np.sqrt(al2); q = np.exp(-a*(r-1)); B = -2/(a*k0e(a)); A = 1-B*k1e(a)
        f = A/r+B*k1e(a*r)*q; g = -A/r**2-B*a*(k0e(a*r)+k1e(a*r)/(a*r))*q
    ur, ut = f/r*c, -g*sn; return ur*c-ut*sn, ur*sn+ut*c

def force(al2):
    """force of the disc on the fluid: total, and the part left without the ideal-flow added mass"""
    if al2 == 0: return -8*np.pi, -8*np.pi
    a = np.sqrt(al2); F = np.pi*al2*(1+4*k1e(a)/(a*k0e(a))); return F, F-np.pi*al2

def solve(H, al2, pose, form='FADE-th', nl=3, inner=(), nt=None, n=7, uold=None, cond=False, U=(1., 0.), body=Disc, whole=0):
    b = body(H, nl, pose, 2, inner, nt); s = Scene(b, H, n, whole); w = sp.diags(s.w); nr = s.gr.n
    add = form.startswith('ADD'); R, L = (s.TR, s.TL) if add else (s.fade(s.TR, True), s.fade(s.TL, False)); T, P, kR = build(s, form)
    m2 = lambda z: np.asarray(z[1].multiply(z[1]).T @ s.w+z[2].multiply(z[2]).T @ s.w) > 1e-26
    fr = np.concatenate([~s.wall & m2(R) & (s.room_on(s.H)[1] if add else True), ~b.fixed()[0] & m2(L) & (~b.fixed()[1] if add else True)]); A = [sp.hstack([a, c]).tocsr() for a, c in zip(R, L)]
    X, Y = [z.ravel() for z in np.meshgrid(s.gr.X, s.gr.Y, indexing='ij')]; g = np.zeros((len(fr), 2)); k = np.flatnonzero(s.wall)
    if uold is None: g[k] = np.column_stack([coefs(np.where(s.wall, z, 0).reshape(s.gr.mx, s.gr.my)).ravel() for z in exact(al2, X, Y, *pose[:2])])[k]
    ks = nr+np.flatnonzero(b.fixed()[0]); g[ks] = U
    K = A[1].T @ w @ A[1]+A[2].T @ w @ A[2]+al2*(A[0].T @ w @ A[0]); K = K.tocsr(); Q = sp.hstack(P).tocsr(); Bx, By = [(Q.T @ w @ a).tocsr() for a in A[1:]]
    rhs = np.zeros_like(g)
    if uold is not None: rhs = al2*np.column_stack([A[0].T @ (s.w*z) for z in uold(s.x, s.y)])
    f = np.flatnonzero(fr); Kf = K[f][:, f]; d = 1/np.sqrt(Kf.diagonal()); D = sp.diags(d); N = len(f); Kf = D @ Kf @ D
    Mp = (Q.T @ w @ Q).tocsr(); e = 1/np.sqrt(Mp.diagonal()); E = sp.diags(e); m = len(e)
    # symmetric positive form: energy + kap (div)' W^-1 (div), old pressure carried (repeated)
    Gx, Gy = E @ Bx[:, f] @ D, E @ By[:, f] @ D; r = (rhs-K @ g)[f]*d[:, None]; h = -e*(Bx @ g[:, 0]+By @ g[:, 1]); lump = np.asarray(abs(E @ Mp @ E).sum(1)).ravel()
    kap = 30*(1+al2); Wi = sp.diags(kap/lump); G = sp.hstack([Gx, Gy]).tocsr(); KK = sp.block_diag([Kf, Kf]).tocsr(); SPD = (KK+G.T @ Wi @ G).tocsc()
    lu = sla.splu(SPD, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); piv = lu.U.diagonal().min()
    p = np.zeros(m); its = 0; rr = r.T.ravel()
    for its in range(1, 200):
        z = lu.solve(rr+G.T @ (p+Wi @ h)); z += lu.solve(rr+G.T @ (p+Wi @ h)-SPD @ z); dv = h-G @ z; p = p+Wi @ dv
        if np.linalg.norm(Wi @ dv) < 1e-9*np.linalg.norm(p): break
        if its > 60 and al2 == 0: break
    v = g.copy(); v[f] += z.reshape(2, -1).T*d[:, None]; q = e*p
    res = K @ v-rhs-np.column_stack([Bx.T @ q, By.T @ q]); F = res[ks].sum(0)
    o = dict(F=F.tolist(), n=[2*N, m], its=its, minpivot=float(piv))
    if cond:
        l = lambda M, **k: sla.eigsh(M, k=1, return_eigenvectors=False, **k)[0]
        lk = sla.splu(Kf.tocsc()); o['cond_K'] = float(l(Kf, which='LM')/l(Kf, sigma=0, OPinv=sla.LinearOperator(Kf.shape, matvec=lk.solve, dtype=float)))
        o['cond_SPD'] = float(l(SPD, which='LM')/l(SPD, sigma=0, OPinv=sla.LinearOperator(SPD.shape, matvec=lu.solve, dtype=float)))
    u = [A[0] @ v[:, k] for k in (0, 1)]; gu = [A[i] @ v[:, k] for i in (1, 2) for k in (0, 1)]
    o['kin'] = float(.5*(s.w*(u[0]**2+u[1]**2)).sum()); o['vis'] = float(sum((s.w*z*z).sum() for z in gu)); o['div'] = float(np.sqrt((s.w*(gu[0]+gu[3])**2).sum()))
    if uold is None and al2 >= 0:
        ex = exact(al2, s.x, s.y, *pose[:2]); o['L2err'] = float(np.sqrt((s.w*sum((a-c)**2 for a, c in zip(u, ex))).sum()/(s.w*sum(c*c for c in ex)).sum()))
    if uold is not None: uo = uold(s.x, s.y); o['kin_old'] = float(.5*(s.w*(uo[0]**2+uo[1]**2)).sum())
    return o, field(s, b, v, U)

def field(s, b, v, U):
    """the solved field at any points (inside the disc: its rigid speed)"""
    nr = s.gr.n
    def u(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float); one = np.ones_like(x); z = 0*one; dist = b.dist(x, y); _p, _q, _ = b.own(x, y); on = (dist > 0) & ((_q < b.g.gy[-1]) if b.kind != 'box' else (abs(_p) < b.a+b.D) & (abs(_q) < b.b+b.D))
        TR = s.gr.table(x, y, (one, z, z, one), *s.gr.cell(x, y), one > 0)[0]; p, q, J = b.own(x, y); TL = b.g.table(p, q, J, *b.g.cell(p, q), on)[0]
        c = np.where(on, b.chi(x, y)[0], 1.); return [np.where(dist <= 0, U[k], c*(TR @ v[:nr, k])+(1-c)*(TL @ v[nr:, k])) for k in (0, 1)]
    return u
