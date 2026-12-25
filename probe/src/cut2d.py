"""2-D test rig for step rules with a moving cut wall (own code, a rig: not the method's space).
Fluid (density 1, viscosity mu) in a closed box with no-slip walls; one free rigid body (disc or ellipse) with inertia.
Space: on a fixed lattice of n x n Q2 cells, u = w(x) * (lattice function) + q(x) * (rigid field of the body's twist);
w vanishes on the body and the walls, q is 1 on the body and 0 on the walls; inside the body only the twist lives.
Volume rows 1, x, y on the wet part of every cell.  Integration: Gauss points on pieces cut at the new AND the old outline.
Rules:
 R0  norm-keeping transport on the old space (carrier: the old field), move, read, one backward Euler solve.
 R1  move, read (u, k), transport carrying the last solve's change k, one solve from ut - k, k = u1 - (ut - k).
 R2  two-step form of R1: move (second-order pose), read (u, older u, k), transport, one solve with 2 dt / 3.
 R2n control: R2 with k = 0 always (plain two-step rule, transport before the solve).
python cut2d.py out.json rule=R2 n=24 spt=60 turns=10 body=ell drift=0.5
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, sys, json, time

NG = 5
REG = 1e-10   # the rig's own number: added to the unit-diagonal mass in every solve, against nearly dependent functions on slivers (a contraction: it cannot raise an energy)
GX, GW = np.polynomial.legendre.leggauss(NG); GX = (GX + 1) / 2; GW = GW / 2


class Rig:
    def __init__(s, n, a, b, L=1., mu=4.5e-4, rhob=10.):
        s.n, s.a, s.b, s.L, s.h, s.mu = n, a, b, L, L / n, mu; s.m1 = 2 * n + 1; s.nn = s.m1 ** 2; s.nd = 2 * s.nn + 3
        s.MX = (rhob - 1.) * np.pi * a * b * np.array([1., 1., (a * a + b * b) / 4]); s.Vg = None

    # ---- geometry
    def amat(s, pose):
        c, ph = pose[:2], pose[2]; R = np.array([[np.cos(ph), -np.sin(ph)], [np.sin(ph), np.cos(ph)]]); return R @ np.diag([1 / s.a ** 2, 1 / s.b ** 2]) @ R.T

    def sb(s, X, pose):
        c, ph = pose[:2], pose[2]; co, si = np.cos(ph), np.sin(ph); d = X - c; x1 = co * d[:, 0] + si * d[:, 1]; x2 = -si * d[:, 0] + co * d[:, 1]
        g = np.sqrt((x1 / s.a) ** 2 + (x2 / s.b) ** 2); m = min(s.a, s.b); gs = np.maximum(g, 1e-300); g1 = x1 / s.a ** 2 / gs; g2 = x2 / s.b ** 2 / gs
        return (g - 1) * m, m * np.c_[co * g1 - si * g2, si * g1 + co * g2]

    def sw(s, X):
        L = s.L; x, y = X.T; f = x * (L - x) / L; g = y * (L - y) / L; return 4 * f * g / L, 4 / L * np.c_[(L - 2 * x) / L * g, f * (L - 2 * y) / L]

    def points(s, poses):
        """Gauss points of the whole box, on pieces cut at every outline in poses -> X, W, cell (i, j)"""
        n, h = s.n, s.h; I, J = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); I, J = I.ravel(), J.ravel(); x0, y0 = I * h, J * h; nc = len(I)
        xb = [x0, x0 + h]
        for p in poses:
            A = s.amat(p); det = A[0, 0] * A[1, 1] - A[0, 1] ** 2; hw = np.sqrt(A[1, 1] / det); xb += [np.full(nc, p[0] - hw), np.full(nc, p[0] + hw)]
            for yy in (y0, y0 + h):                                    # the outline on the cell's lower and upper line
                dy = yy - p[1]; q = (A[0, 1] * dy) ** 2 - A[0, 0] * (A[1, 1] * dy ** 2 - 1); r = np.sqrt(np.where(q > 0, q, np.nan))
                for sg in (-1, 1): xb.append(p[0] + (-A[0, 1] * dy + sg * r) / A[0, 0])
        xb = np.stack(xb, 1); xb = np.where(np.isnan(xb), x0[:, None], xb); xb = np.sort(np.clip(xb, x0[:, None], (x0 + h)[:, None]), 1)
        xl = xb[:, :-1]; dx = np.diff(xb, axis=1)                                                          # (nc, kx)
        xg = xl[:, :, None] + dx[:, :, None] * GX; wx = dx[:, :, None] * GW                                 # (nc, kx, NG)
        yb = [np.broadcast_to(y0[:, None, None], xg.shape), np.broadcast_to((y0 + h)[:, None, None], xg.shape)]
        for p in poses:
            A = s.amat(p); d = xg - p[0]; q = (A[0, 1] * d) ** 2 - A[1, 1] * (A[0, 0] * d * d - 1); r = np.sqrt(np.where(q > 0, q, np.nan))
            for sg in (-1, 1): yb.append(p[1] + (-A[0, 1] * d + sg * r) / A[1, 1])
        yb = np.stack(yb, 3); yb = np.where(np.isnan(yb), y0[:, None, None, None], yb); yb = np.sort(np.clip(yb, y0[:, None, None, None], (y0 + h)[:, None, None, None]), 3)
        yl = yb[..., :-1]; dy = np.diff(yb, axis=3); yg = yl[..., None] + dy[..., None] * GX; wy = dy[..., None] * GW   # (nc, kx, NG, ky, NG)
        Xg = np.broadcast_to(xg[..., None, None], yg.shape); W = wx[..., None, None] * wy; k = W > 1e-30
        ci = np.broadcast_to(I[:, None, None, None, None], yg.shape)[k]; cj = np.broadcast_to(J[:, None, None, None, None], yg.shape)[k]
        return np.c_[Xg[k], yg[k]], W[k], ci, cj

    # ---- the space at points
    def ops(s, X, ci, cj, pose, grad=True):
        """sparse rows: E[c] value of component c; G[c][d] its derivative along d; inb: inside the body"""
        n, h, nn = s.n, s.h, s.nn; N = len(X); sbv, sbg = s.sb(X, pose); inb = sbv < 0; swv, swg = s.sw(X); sbv = np.where(inb, 1., sbv)
        D = sbv * swv + h * (sbv + swv); num = sbv * swv; dn = sbg * swv[:, None] + sbv[:, None] * swg; w = num / D; wg = (dn * D[:, None] - num[:, None] * (dn + h * (sbg + swg))) / D[:, None] ** 2
        q = swv / (sbv + swv); qg = (swg * (sbv + swv)[:, None] - swv[:, None] * (sbg + swg)) / (sbv + swv)[:, None] ** 2
        w = np.where(inb, 0., w); wg[inb] = 0; q = np.where(inb, 1., q); qg[inb] = 0
        t = np.c_[X[:, 0] / h - ci, X[:, 1] / h - cj]; l = lambda t: np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], 1); dl = lambda t: np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], 1) / h
        lx, ly, dx, dy = l(t[:, 0]), l(t[:, 1]), dl(t[:, 0]), dl(t[:, 1]); ph = (lx[:, :, None] * ly[:, None, :]).reshape(N, 9); px = (dx[:, :, None] * ly[:, None, :]).reshape(N, 9); py = (lx[:, :, None] * dy[:, None, :]).reshape(N, 9)
        col = ((2 * ci)[:, None, None] + np.arange(3)[None, :, None]) * s.m1 + (2 * cj)[:, None, None] + np.arange(3)[None, None, :]; col = col.reshape(N, 9); ip = np.arange(0, 9 * N + 1, 9)
        mk = lambda v: sp.csr_matrix((v.ravel(), col.ravel(), ip), (N, nn))
        r = X - pose[:2]; R = np.zeros((N, 2, 3)); R[:, 0, 0] = 1; R[:, 1, 1] = 1; R[:, 0, 2] = -r[:, 1]; R[:, 1, 2] = r[:, 0]; T = q[:, None, None] * R
        Z = sp.csr_matrix((N, nn)); V = mk(w[:, None] * ph); E = [sp.hstack([V, Z, sp.csr_matrix(T[:, 0])], format='csr'), sp.hstack([Z, V, sp.csr_matrix(T[:, 1])], format='csr')]
        if not grad: return E, None, inb
        dR = np.zeros((N, 2, 2, 3)); dR[:, 0, 1, 2] = -1; dR[:, 1, 0, 2] = 1; dT = qg[:, None, :, None] * R[:, :, None, :] + q[:, None, None, None] * dR
        Gd = [mk(wg[:, [d]] * ph + w[:, None] * (px, py)[d]) for d in (0, 1)]
        G = [[sp.hstack([Gd[d] if c == 0 else Z, Gd[d] if c == 1 else Z, sp.csr_matrix(dT[:, c, d])], format='csr') for d in (0, 1)] for c in (0, 1)]
        return E, G, inb

    def build(s, pose, pold):
        X, W, ci, cj = s.points([pose, pold]); E, G, inb = s.ops(X, ci, cj, pose); Wd = sp.diags(W); nd = s.nd
        M = (E[0].T @ Wd @ E[0] + E[1].T @ Wd @ E[1]).tolil(); M[nd - 3:, nd - 3:] = M[nd - 3:, nd - 3:].toarray() + np.diag(s.MX); M = M.tocsr()
        K = sp.csr_matrix((nd, nd))
        for c in (0, 1):
            for d in (0, 1): K = K + G[c][d].T @ Wd @ G[c][d] + G[c][d].T @ Wd @ G[d][c]
        K = s.mu * K; wet = ~inb; cell = ci * s.n + cj; div = (G[0][0] + G[1][1]); rows = []
        for psi in (np.ones(len(W)), X[:, 0] / s.h - ci - .5, X[:, 1] / s.h - cj - .5):
            S = sp.csr_matrix((np.where(wet, W * psi, 0.), (cell, np.arange(len(W)))), (s.n ** 2, len(W))); rows.append(S @ div)
        B = sp.vstack(rows, format='csr'); nrm = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel()); keep = nrm > 0; B = sp.diags(1 / nrm[keep]) @ B[keep]
        d = M.diagonal(); act = np.flatnonzero(d > 1e-300); wetc = np.unique(cell[wet]); return dict(wetc=wetc, pose=np.array(pose), X=X, W=W, ci=ci, cj=cj, E=E, G=G, M=M, K=K, B=B, act=act, sc=1 / np.sqrt(d[act]), inb=inb)

    def val(s, sp_, a): return np.c_[sp_['E'][0] @ a, sp_['E'][1] @ a]

    def skew(s, sp_, c):
        """N with <v, N u> = (1/2) int (c . grad u) . v - (c . grad v) . u"""
        E, G, W = sp_['E'], sp_['G'], sp_['W']; P = 0
        for k in (0, 1): P = P + E[k].T @ (sp.diags(W * c[:, 0]) @ G[k][0] + sp.diags(W * c[:, 1]) @ G[k][1])
        return .5 * (P - P.T)

    def msolve(s, sp_, Z, rhs):
        """solve Z y = rhs on the live unknowns, scaled by the mass diagonal"""
        i, sc = sp_['act'], sp_['sc']; D = sp.diags(sc); A = (D @ Z[i][:, i] @ D + REG * sp.eye(len(i))).tocsc(); lu = spl.splu(A); y = np.zeros(rhs.shape); r = rhs[i].T * sc
        x = lu.solve(r.T); x = x + lu.solve(r.T - A @ x); y[i] = (x.T * sc).T; return y

    def solve(s, sp_, load, c):
        """min (u'Mu / 2 - u'load) / c + u'Ku / 2 with B u = 0 (volume rows), on the live unknowns"""
        i, sc = sp_['act'], sp_['sc']; u = np.zeros(s.nd); rb = 0.; load0 = load
        if s.Vg is not None:                                                # the body's velocity given (its axis held): two unknowns less, their force is part of the solve
            j = np.array([s.nd - 3, s.nd - 2]); keep = ~np.isin(i, j); i, sc = i[keep], sc[keep]; u[j] = s.Vg; load = load - c * ((sp_['M'] / c + sp_['K']) @ u); rb = -(sp_['B'] @ u)
        D = sp.diags(sc); A = D @ (sp_['M'] / c + sp_['K'])[i][:, i] @ D + REG / c * sp.eye(len(i)); B = sp_['B'][:, i] @ D; m = B.shape[0]; ev = A.diagonal().mean()
        S = sp.bmat([[A, B.T * ev], [B * ev, -1e-11 * ev * sp.eye(m)]], format='csc'); lu = spl.splu(S); r = np.r_[sc * load[i] / c, ev * rb + np.zeros(m)]; x = lu.solve(r); x = x + lu.solve(r - S @ x); u[i] = sc * x[:len(i)]; s.power = 0.
        if s.Vg is not None: F = ((sp_['M'] / c + sp_['K']) @ u + sp_['B'].T @ (ev * x[len(i):]))[j] - load0[j] / c; s.power = float(F @ s.Vg)      # what the holder of the axis feeds in, a unit time
        return u, float(np.abs(sp_['B'] @ u).max())

    def read(s, new, old, fields):
        """M-projection onto the new space of fields that live on the old space"""
        Eo, _, _ = s.ops(new['X'], new['ci'], new['cj'], old['pose'], grad=False); W = new['W']; out = []; ld = []
        for a in fields:
            l = new['E'][0].T @ (W * (Eo[0] @ a)) + new['E'][1].T @ (W * (Eo[1] @ a)); l[-3:] += s.MX * a[-3:]; ld.append(l)
        return ld


def run(rule='R2', n=24, spt=60, turns=10., body='ell', drift=0.5, mu=4.5e-4, rhob=10., log=0, out=None, steps=0, x0=0.52, y0=0.47, start=0, pin=0):
    a, b = (.2, .12) if body == 'ell' else (.15, .15); s = Rig(n, a, b, mu=mu, rhob=rhob); dt = 2 * np.pi / spt; N = steps or int(round(turns * spt)); pose = np.array([x0, y0, .3]); nd = s.nd
    U0 = np.array([drift * .15 * np.cos(.7), drift * .15 * np.sin(.7), 1.]); s.Vg = U0[:2].copy() if pin else None; sp0 = s.build(pose, pose); M = sp0['M']
    a0 = np.zeros(nd); a0[-3:] = U0; u, _ = s.solve(dict(sp0, K=0 * sp0['K']), M @ a0, 1.)                 # the start: the body's twist, the nearest volume-keeping field
    um = None; k = np.zeros(nd); base = rule[:2]; rec = dict(pose=[], U=[], E=[], En=[], born=[], div=0., L=[], Wd=[]); spc = sp0; E0 = .5 * u @ M @ u; rec['E0'] = E0; t0 = time.time(); Uold = u[-3:].copy(); posem = None
    for _ in range(start if base != 'R0' else 0):                                   # the start's kick: steps at the first pose whose state is thrown away, k kept
        Nk = s.skew(sp0, s.val(sp0, u)); ut = s.msolve(sp0, M + dt / 2 * Nk, (M - dt / 2 * Nk) @ u + M @ k); w = ut - k; k = s.solve(sp0, M @ w, dt)[0] - w
    rec['En0'] = float(E0 + .25 * k @ M @ k)
    for it in range(N):
        first = um is None
        if base == 'R0':
            c = s.val(spc, u); Nk = s.skew(spc, c); Mo = spc['M']; ut = s.msolve(spc, Mo + dt / 2 * Nk, (Mo - dt / 2 * Nk) @ u)
            pn = pose + dt * u[-3:]; new = s.build(pn, pose); lw, = s.read(new, spc, [ut]); u1, dv = s.solve(new, lw, dt); En = .5 * u1 @ new['M'] @ u1; k1 = k; um1 = u
        else:
            pn = pose + dt * u[-3:] if (base == 'R1' or first) else pose + dt * (1.5 * u[-3:] - .5 * Uold)
            new = s.build(pn, pose); Mn = new['M']; fl = [u, k] + ([] if first else [um]); P = s.msolve(new, Mn, np.stack(s.read(new, spc, fl), 1)); up, kp = P[:, 0], P[:, 1]; rec['rl'] = rec.get('rl', 0.) + float(.5 * (u @ spc['M'] @ u - up @ Mn @ up))
            if rule == 'R2n': kp = 0 * kp
            if base == 'R1' or first:
                Nk = s.skew(new, s.val(new, up)); ut = s.msolve(new, Mn + dt / 2 * Nk, (Mn - dt / 2 * Nk) @ up + Mn @ kp); w = ut - kp; u1, dv = s.solve(new, Mn @ w, dt); k1 = u1 - w; En = .5 * u1 @ Mn @ u1 + .25 * k1 @ Mn @ k1
                if base == 'R2': k1 = k1 * 2 / 3
            else:
                ump = P[:, 2]; cc = 2 * dt / 3; Nk = s.skew(new, s.val(new, 2 * up - ump)); ut = s.msolve(new, Mn + cc * Nk, Mn @ ((4 * up - ump) / 3 + kp)); w = ut - kp; u1, dv = s.solve(new, Mn @ w, cc); k1 = u1 - w
                z = 2 * u1 - up; En = .25 * (u1 @ Mn @ u1 + z @ Mn @ z) + .75 * k1 @ Mn @ k1
            um1 = up
        born = int(len(np.setdiff1d(new['act'], spc['act'])) + len(np.setdiff1d(new['wetc'], spc['wetc']))); Uold = u[-3:].copy(); u, um, k, pose, spc = u1, um1, k1, pn, new
        v = s.val(spc, u); X = spc['X'] - .5; Lz = float(spc['W'] @ (X[:, 0] * v[:, 1] - X[:, 1] * v[:, 0]) + s.MX[2] * u[-1] + s.MX[0] * ((pose[0] - .5) * u[-2] - (pose[1] - .5) * u[-3]))
        rec['U'].append(u[-3:].tolist()); rec['E'].append(float(.5 * u @ spc['M'] @ u)); rec['En'].append(float(En)); rec['born'].append(born); rec['Wd'].append(dt * s.power); rec['div'] = max(rec['div'], dv); rec['L'].append(round(Lz, 9))
        if it % 10 == 0 or it == N - 1: rec['pose'].append(pose.tolist())
        if log and it % log == 0: print(it, 'pose', np.round(pose, 4), 'U', np.round(u[-3:], 5), 'E %.6e En %.6e' % (rec['E'][-1], En), 'born', born, 'div %.1e' % dv, 'pts', len(spc['W']), 'act', len(spc['act']), round(time.time() - t0, 1), flush=True)
    rec.update(rule=rule, n=n, spt=spt, pin=pin, start=start, turns=turns, body=body, drift=drift, mu=mu, rhob=rhob, seconds=round(time.time() - t0, 1))
    if out: json.dump(rec, open(out, 'w'))
    return rec


if __name__ == '__main__':
    kw = {}
    for q in sys.argv[2:]:
        k, v = q.split('='); kw[k] = v if k in ('rule', 'body') else (int(v) if k in ('n', 'spt', 'log', 'steps', 'start', 'pin') else float(v))
    run(out=sys.argv[1], **kw)
