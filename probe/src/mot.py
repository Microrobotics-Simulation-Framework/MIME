"""a body on a straight path through the lattice, backward Euler, unsteady Stokes, viscosity 1; the old field is one function (old fluid field; old body's velocity inside the old body).
python mot.py shape form gam rep N speed n1,n2,.. (steps a cell)"""
import f2, f3, rep, numpy as np, numba as nb, sys
@nb.njit(cache=True)
def inside(P, off, b, x, y):
    for i in range(off[b], off[b + 1]):
        j = i + 1 if i + 1 < off[b + 1] else off[b]
        if (P[j, 0] - P[i, 0]) * (y - P[i, 1]) - (P[j, 1] - P[i, 1]) * (x - P[i, 0]) < 0: return False
    return True
@nb.njit(cache=True)
def load(T, P, off, Po, h, L, x0, y0, cen, ceno, Uo, cof, gx, gw):
    """int over the trapezoids of u_old . (local functions), one moving body (number 0)"""
    n = 21; f = np.zeros(n); m = len(off) - 1; D = np.zeros(m + 4); Gx = np.zeros(m + 4); Gy = np.zeros(m + 4); N = np.zeros(9); Nx = np.zeros(9); Ny = np.zeros(9)
    for t in range(len(T)):
        xl, xr, bl, br, tl, tr = T[t]; ins = -1
        for b in range(m):
            if inside(Po, off, b, .5 * (xl + xr), .25 * (bl + br + tl + tr)): ins = b
        for i in range(len(gx)):
            s = gx[i]; x = xl + (xr - xl) * s; yb = bl + (br - bl) * s; yt = tl + (tr - tl) * s
            for j in range(len(gx)):
                y = yb + (yt - yb) * gx[j]; w = gw[i] * gw[j] * (xr - xl) * (yt - yb)
                if w <= 0: continue
                f2.q2(x, y, x0, y0, h, h, N, Nx, Ny)
                if ins >= 0:
                    if ins == 0: u0 = Uo[0] - Uo[2] * (y - ceno[1]); u1 = Uo[1] + Uo[2] * (x - ceno[0])
                    else: u0 = u1 = 0.0
                else:
                    W, a, c = f2.weight(Po, off, x, y, h, L, D, Gx, Gy, None); s_, a, c = f2.lift(0, W, D, Gx, Gy, h)
                    u0 = s_ * (Uo[0] - Uo[2] * (y - ceno[1])); u1 = s_ * (Uo[1] + Uo[2] * (x - ceno[0]))
                    for k in range(9): u0 += W * N[k] * cof[k, 0]; u1 += W * N[k] * cof[k, 1]
                W, a, c = f2.weight(P, off, x, y, h, L, D, Gx, Gy, None); s_, a, c = f2.lift(0, W, D, Gx, Gy, h)
                for k in range(9): f[k] += w * W * N[k] * u0; f[k + 9] += w * W * N[k] * u1
                f[18] += w * s_ * u0; f[19] += w * s_ * u1; f[20] += w * s_ * (-(y - cen[1]) * u0 + (x - cen[0]) * u1)
    return f
def run(shape, form, gam, rp, N, speed, n, cells=2.0, nq=6, st=0.0, evl=None):
    h = 1 / N; dirn = np.array([.31, 1.0]); dirn /= np.hypot(*dirn); U = np.r_[speed * dirn, 0]; dt = h / (speed * n); M = 1 / dt
    b0 = dict(disc=lambda: f2.disc((.45, .37), .171, 64, .013), box=lambda: f2.box((.45, .37), .15, .11, .37), flat=lambda: f2.box((.45, .37), .16, .11))[shape]()
    b0 = b0 + dirn * h * st; c0 = np.array([.45, .37]) + dirn * h * st
    kw = dict(N=N, form=form, gam=gam, pairtie=getattr(rep, rp) if rp != '-' else None, nq=nq)
    fx = f2 if form != 'B' else f3
    if form == 'B': kw.update(split=True, ftie=rep.fties(1.))
    gx, gw = f2.G[nq]
    S = fx.assemble([b0], cen=[c0], **kw); fx.solve(S, U=U); out = []; ev = 0; vol = 0; cx = []
    for q in range(1, int(cells * n) + 1):
        d = dirn * h * q / n; do = dirn * h * (q - 1) / n; b = [b0 + d]; o = [b0 + do]; c = c0 + d; co = c0 + do
        A = fx.assemble(b, cen=[c], M=M, old=o, **kw); fu = np.zeros(A.nu); fl = np.zeros(3); 
        for (i, j), (T, lab, id_, ks) in A.cells.items():
            Tn = S.cells.get((i, j))
            for k, g in enumerate(ks):
                Q = T[id_ == k]; go = np.zeros(len(Q), int) - 1
                if Tn is not None:
                    if len(Tn[3]) == 1: go[:] = Tn[3][0]
                    else:                  # which old piece holds each trapezoid's middle
                        for t in range(len(Q)):
                            x = .5 * (Q[t, 0] + Q[t, 1]); y = Q[t, 2:].mean(); V = Tn[0]; s_ = np.clip((x - V[:, 0]) / (V[:, 1] - V[:, 0]), 0, 1); dd = np.maximum(np.maximum(V[:, 0] - x, x - V[:, 1]), 0) + np.maximum(np.maximum(V[:, 2] + s_ * (V[:, 3] - V[:, 2]) - y, y - V[:, 4] - s_ * (V[:, 5] - V[:, 4])), 0); go[t] = Tn[3][Tn[2][dd.argmin()]]
                for v in set(go):
                    cf = np.zeros((9, 2)) if v < 0 else np.c_[S.u[S.dof[v], 0], S.u[S.dof[v] + S.nn, 0]]
                    f = load(Q[go == v], A.par[0], A.par[1], o[0], h, 1., i * h, j * h, c, co, U, cf, gx, gw); dd = np.r_[A.dof[g], A.dof[g] + A.nn]; np.add.at(fu, dd, M * f[:18]); fl += M * f[18:]
        F = fx.solve(A, U=U, fu=fu) - fl; out.append(F[:2] @ dirn); ev += len(A.bits) != len(S.bits) or [x[0] for x in A.bits] != [x[0] for x in S.bits]
        if evl is not None and A.bits != S.bits: evl.append((st + q / n, len(S.bits), len(A.bits), sorted(set(A.bits) ^ set(S.bits)), min(A.area)))
        r = (A.B @ A.u)[:, 0] + A.Bl @ U; vol = max(vol, np.abs(r[[z[0] for z in A.pid]]).max() / (speed * h)); S = A
    return np.array(out), ev, vol
if __name__ == '__main__':
    shape, form, gam, rp, N, speed = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], int(sys.argv[5]), float(sys.argv[6])
    cells = float(sys.argv[8]) if len(sys.argv) > 8 else 2.
    nq = int(sys.argv[9]) if len(sys.argv) > 9 else 6
    st = float(sys.argv[10]) if len(sys.argv) > 10 else 0.; skip = float(sys.argv[11]) if len(sys.argv) > 11 else .25
    for n in [int(v) for v in sys.argv[7].split(',')]:
        evl = []; F, ev, vol = run(shape, form, gam, rp, N, speed, n, cells, nq, st, evl); k0 = max(int(n * skip), 2); F = F[k0:]; m = np.abs(F).mean(); j = np.abs(np.diff(F)); s2 = np.abs(F[2:] - 2 * F[1:-1] + F[:-2])
        print('M', shape, form, gam, rp, 'N', N, 'v', speed, 'n', n, 'events', ev, 'mean %.6f' % m, 'jump max %.3e med %.1e' % (j.max() / m, np.median(j) / m), 'spike %.3e' % (s2.max() / m), 'cellflux %.1e' % vol, 'range %.3f' % ((F.max() - F.min()) / m), 'nq', nq, 'at', ' '.join('%.4f:%.1e' % (st + (k + 1 + k0) / n, s2[k] / m) for k in np.argsort(-s2)[:6]), flush=True)
        if st: print('  events', [(round(float(a), 5), b, c, str(d).replace(' ', ''), '%.0e' % e) for a, b, c, d, e in evl], flush=True)
