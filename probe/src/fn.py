"""Plane rig 2: a disc over the floor of a CLOSED box. Arm N (the joined form):
   velocity = sum_e H_e U_e + sum_e (psi_e - psibar) rot grad H_e + chi x lattice Q2,
   H_e = cubic of wall e's share, chi = 1 - sum H_e (open water's share, exactly zero where floor and disc are closer than G),
   psibar = share-weighted mean of the walls' potentials. Vertex-hat rows hold div of the WHOLE velocity (the lift's part is data).
 Arm R (reference set, zero divergence everywhere): curl(H_disc psi_disc) + curl(weight^2 x lattice splines).
 Arm Q (after card 8 failed at gap .1): velocity = T x curl(pair potential) + (1 - T)(1 - c0) x lattice Q2, where the pair potential is the
   cubic across the gap in eta = d0 / (d0 + d1) with value and slope of both walls (no cut-off inside it), T = 1 - m (1 - c1),
   m = 0 where d0 + d1 < 1 cell and 1 beyond 2 cells, c_e = 1 on wall e and 0 beyond 2 cells. Rows as N.
 Arm F (reference set for Q): curl(pair potential x cut-off of FIXED reach 1 from the disc) + curl(weight^2 x lattice splines).
 Arm P: as Q with the two lengths FIXED (film under .5, reach 1.) instead of 1 and 2 cells: a second road to the same limit.
 Unknown besides the lattice: the disc's level. Steady, viscosity 1.
Usage: python fn.py OUT NCELL GAP1,GAP2,... [ARMS]
"""
import sys, json, math
import numpy as np
import kx, fm
from fm import J, R, LB, CX


def smooth01(t):
    """jet of s(t) = t^2 (3 - 2 t) clipped to [0, 1]"""
    tv = np.clip(t.v, 0., 1.); ins = (t.v > 0) & (t.v < 1); return t.fun(tv * tv * (3 - 2 * tv), np.where(ins, 6 * tv * (1 - tv), 0.), np.where(ins, 6 - 12 * tv, 0.))


def shares(X, c, h):
    D = 2 * h; G = h; x, y, d0, d1, eta = fm.geom(X, c)
    def a(d):
        on = d.v < D; dv = J(np.where(on, d.v, 1.), d.gx, d.gy, d.xx, d.xy, d.yy); q = (1 - dv * (1 / D)); return (q * q * dv.inv()) * (on * 1.)
    af = a(d0); ad = a(d1); a0 = smooth01((d0 + d1) * (1 / G) - 1.) * (1 / D); S = af + ad + a0; Si = S.inv()
    sf = af * Si; sd = ad * Si; Hf = sf * sf * (3 - 2 * sf); Hd = sd * sd * (3 - 2 * sd)
    return x, y, Hf, Hd


def rot_term(f, H):
    """u = f rot grad H and its gradient"""
    u = np.stack([f.v * H.gy, -f.v * H.gx], -1)
    G = np.stack([np.stack([f.gx * H.gy + f.v * H.xy, f.gy * H.gy + f.v * H.yy], -1), np.stack([-(f.gx * H.gx + f.v * H.xx), -(f.gy * H.gx + f.v * H.xy)], -1)], -2)
    return u, G


def lifts(X, c, U, h):
    """the lift for the disc's motion U and for a unit level; chi and its gradient"""
    x, y, Hf, Hd = shares(X, c, h); den = Hd + Hf; ok = den.v > 1e-200
    dj = J(np.where(ok, den.v, 1.), den.gx, den.gy, den.xx, den.xy, den.yy); frac = (Hd * dj.inv()) * (ok * 1.)       # psibar = frac * psi_disc (floor: 0)
    out = []
    for P in (U[0] * (y - c[1]) - U[1] * (x - c[0]), J(1. + 0 * X[:, 0])):
        pb = frac * P; u1, G1 = rot_term(P - pb, Hd); u2, G2 = rot_term(-pb, Hf)
        u0 = np.stack([Hd.v * P.gy, -Hd.v * P.gx], -1)
        G0 = np.stack([np.stack([Hd.gx * P.gy + Hd.v * P.xy, Hd.gy * P.gy + Hd.v * P.yy], -1), np.stack([-(Hd.gx * P.gx + Hd.v * P.xx), -(Hd.gy * P.gx + Hd.v * P.xy)], -1)], -2)
        out.append((u0 + u1 + u2, G0 + G1 + G2))
    chi = 1 - Hd - Hf
    return out, chi.v, np.stack([chi.gx, chi.gy], -1), Hd


def cut(d, D):
    on = d.v < D; t = J(np.where(on, d.v / D, 1.), d.gx / D, d.gy / D, d.xx / D, d.xy / D, d.yy / D); q = 1 - t; return (q * q * (1 + 2 * t)) * (on * 1.)


def lifts_q(X, c, U, h):
    x, y, d0, d1, eta = fm.geom(X, c); m = smooth01((d0 + d1) * (1 / h) - 1.); c1 = cut(d1, 2 * h); c0 = cut(d0, 2 * h); T = 1 - m * (1 - c1); chi = (1 - T) * (1 - c0)
    ps, lv = fm.lift(X, c, U); return [rot_term(T, ps), rot_term(T, lv)], chi.v, np.stack([chi.gx, chi.gy], -1), None


def local_N(X, chi, gchi, x0, y0, h, i, j, n):
    t = (X[:, 0] - x0) / h; r = (X[:, 1] - y0) / h
    L = lambda t: (np.stack([2 * (t - .5) * (t - 1), -4 * t * (t - 1), 2 * t * (t - .5)], 1), np.stack([4 * t - 3, -8 * t + 4, 4 * t - 1], 1) / h)
    a, da = L(t); b, db = L(r); m = len(X)
    N = (a[:, :, None] * b[:, None, :]).reshape(m, 9); Nx = (da[:, :, None] * b[:, None, :]).reshape(m, 9); Ny = (a[:, :, None] * db[:, None, :]).reshape(m, 9)
    f = chi[:, None] * N; gf = np.stack([gchi[:, 0, None] * N + chi[:, None] * Nx, gchi[:, 1, None] * N + chi[:, None] * Ny], -1)
    Ub = np.zeros((m, 18, 2)); Gb = np.zeros((m, 18, 2, 2))
    for k in range(2): Ub[:, k::2, k] = f; Gb[:, k::2, k, :] = gf
    I = (2 * i + np.arange(3))[:, None] + 0 * np.arange(3)[None, :]; Jn = 0 * np.arange(3)[:, None] + (2 * j + np.arange(3))[None, :]
    ok = (I > 0) & (I < 2 * n) & (Jn > 0) & (Jn < 2 * n); node = np.where(ok, I * (2 * n + 1) + Jn, -1).ravel()
    return Ub, Gb, np.where(np.repeat(node, 2) >= 0, 2 * np.repeat(node, 2) + np.tile([0, 1], 9), -1)


def solve(arm, n, gap, U, nx=40, ny=10):
    c = np.array([CX, R + gap]); h = LB / n; U = np.asarray(U, float); nl = (n - 2) ** 2 if arm in 'RF' else 2 * (2 * n + 1) ** 2; nd = nl + 1
    A = np.zeros((nd, nd)); b = np.zeros(nd); c0 = 0.; hrow = {}; hrhs = {}; habs = {}
    for i in range(n):
        for j in range(n):
            x0 = i * h; y0 = j * h; X, W = fm.points(x0, x0 + h, y0, y0 + h, c, nx, ny)
            if not len(X): continue
            if arm == 'R':
                x, y, Hf, Hd = shares(X, c, h); P = U[0] * (y - c[1]) - U[1] * (x - c[0]); uL, GL = fm.uG(Hd * P); uC, GC = fm.uG(Hd)
                Ub, Gb, idx = kx.local_B(X, c, x0, y0, h, i, j, n)
            elif arm == 'F':
                x, y, d0, d1, eta = fm.geom(X, c); tau = cut(d1, 1.0); ps, lv = fm.lift(X, c, U); uL, GL = fm.uG(ps * tau); uC, GC = fm.uG(lv * tau)
                Ub, Gb, idx = kx.local_B(X, c, x0, y0, h, i, j, n)
            else:
                (lu, lc), chi, gchi, Hd = (lifts_q(X, c, U, h if arm == 'Q' else .5) if arm in 'QP' else lifts(X, c, U, h)); uL, GL = lu; uC, GC = lc; Ub, Gb, idx = local_N(X, chi, gchi, x0, y0, h, i, j, n)
            k = idx >= 0; ix = np.r_[idx[k], nd - 1]; Ub = np.concatenate([Ub[:, k], uC[:, None, :]], 1); Gb = np.concatenate([Gb[:, k], GC[:, None]], 1)
            if arm in 'NQP':
                dv = Gb[:, :, 0, 0] + Gb[:, :, 1, 1]; dL = GL[:, 0, 0] + GL[:, 1, 1]; t = (X[:, 0] - x0) / h; r_ = (X[:, 1] - y0) / h
                for a_ in (0, 1):
                    for b_ in (0, 1):
                        hat = (t if a_ else 1 - t) * (r_ if b_ else 1 - r_); key = (i + a_, j + b_)
                        if key not in hrow: hrow[key] = np.zeros(nd); hrhs[key] = 0.; habs[key] = 0.
                        hrow[key][ix] += (W * hat) @ dv; hrhs[key] += (W * hat) @ dL; habs[key] += (W * hat) @ np.abs(GL).sum((1, 2))
            E = (Gb + Gb.swapaxes(-1, -2)) / 2; EL = (GL + GL.swapaxes(-1, -2)) / 2; WE = W[:, None, None, None] * E
            A[np.ix_(ix, ix)] += 2 * np.einsum('pakl,pbkl->ab', WE, E); b[ix] += 2 * np.einsum('pakl,pkl->a', WE, EL); c0 += W @ (EL ** 2).sum((1, 2))
    al = np.flatnonzero(np.diag(A) > 0); D = 1 / np.sqrt(np.diag(A)[al]); As = A[np.ix_(al, al)] * D[:, None] * D[None, :]; bs = b[al] * D; info = dict(alive=int(len(al))); yp = np.zeros(len(al))
    if arm in 'NQP':
        ks = sorted(hrow); lat = al[:-1] if al[-1] == nd - 1 else al
        full = [k_ for k_ in ks if np.abs(hrow[k_][lat]).max() > 0]; empty = [k_ for k_ in ks if k_ not in set(full)]
        info['unpaid'] = float(max([abs(hrhs[k_]) / (habs[k_] + 1e-300) for k_ in empty] + [0.])); info['unpaid_level'] = float(max([abs(hrow[k_][nd - 1]) for k_ in empty] + [0.])); info['empty'] = len(empty)
        B = np.array([hrow[k_][al] for k_ in full]) * D[None, :]; rh = np.array([hrhs[k_] for k_ in full]); nb = np.linalg.norm(B, axis=1); B /= nb[:, None]; rh /= nb
        Uu, s, Vt = np.linalg.svd(B, full_matrices=True); rk = int((s > 1e-6 * s[0]).sum()); Z = Vt[rk:].T; yp = -Vt[:rk].T @ ((Uu[:, :rk].T @ rh) / s[:rk])
        info.update(rows=len(full), rank=rk, rowres=float(np.abs(B @ yp + rh).max() / (np.abs(rh).max() + 1e-300)))
    else:
        Z = np.eye(len(al))
    Rm = Z.T @ As @ Z; ev, V = np.linalg.eigh(Rm); keep = ev > 1e-12 * ev[-1]; g = Z.T @ (bs + As @ yp); y = yp - Z @ (V[:, keep] @ ((V[:, keep].T @ g) / ev[keep])); cf = np.zeros(nd); cf[al] = D * y
    return dict(arm=arm, n=n, gap=gap, S=float(cf @ A @ cf + 2 * b @ cf + 2 * c0), level=float(cf[-1]), dropped=int((~keep).sum()), **info)


if __name__ == '__main__':
    out, n, gaps = sys.argv[1], int(sys.argv[2]), [float(g) for g in sys.argv[3].split(',')]; arms = sys.argv[4] if len(sys.argv) > 4 else 'NR'; res = []
    for name, U in (('push', (0., -1.)), ('slide', (1., 0.))):
        for gap in gaps:
            for arm in arms:
                r = solve(arm, n, gap, U); r['move'] = name; res.append(r)
                print(name, 'cells %d gap %g %s S %.6g level %.4g' % (n, gap, arm, r['S'], r['level']), ' '.join('%s %.2e' % (k, r[k]) for k in ('unpaid', 'unpaid_level', 'rowres') if k in r), 'rows %s empty %s' % (r.get('rows'), r.get('empty')), flush=True)
    json.dump(res, open(out, 'w'))
