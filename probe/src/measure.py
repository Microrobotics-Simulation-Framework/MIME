"""measure.py: the reads of one iterate against the reference (sizes over |Ds|_F; ds6 = least and largest eigenvalue of the symmetric difference)."""
import numpy as np
from dd import DD, tm, mv
nr = np.linalg.norm; sy = lambda A: (A + A.T) / 2; ev = lambda A: np.linalg.eigvalsh(sy(A))[[0, -1]]
class Judge:
    def __init__(s, Y, Us, Ps, res):
        s.Y, s.Us, s.Ps = Y, Us, Y.pj(Ps); s.K = (Y.D.T @ Y.D).tocsr(); s.E = Y.E(Us); s.n = nr(s.E.f()); s.Ds = s.E.f(); r = tm(s.Ps, Y.rows(Us)); R = DD(Y.D0) - tm(Y.F, Us) - tm(Y.G, s.Ps); s.u = nr(Y.D @ Us.f(), axis=0)
        res['reference'] = dict(D=s.Ds.tolist(), size=s.n, asym=nr((s.E - s.E.T).f()) / 2 / s.n, reaction_minus_energy=nr((R - s.E).f()) / s.n, row_term=nr(r.f()) / s.n, amplification=nr(s.u)**2 / s.n, lift=nr(Y.D0) / s.n, pos=float(ev(s.Ds)[0] / s.n))
        L = np.longdouble; D = Y.D.astype(L); U = Us.h.astype(L) + Us.l.astype(L); V = D @ U; c = Y.F.astype(L).T @ U; El = Y.D0.astype(L) - c - c.T + V.T @ V; res['reference']['longdouble_minus_dd'] = float(nr((El - s.E.h.astype(L) - s.E.l.astype(L)).astype(float)) / s.n); del D, U, V
        # one unit of rounding on every stored entry: first-order change of the exact drag (the read with the multiplier term, at the reference); and the double-precision read of the reference itself
        from types import SimpleNamespace; out = []; Ur = Us.f(); q = Y.E(DD(Ur)); res['reference']['double_read_of_reference'] = nr(Y.Ed(Ur) - s.Ds) / s.n
        for sd in range(3):
            g = np.random.default_rng(sd); pt = lambda A: A * g.uniform(-1, 1, A.shape) * 2.**-53
            dD, dB = Y.D.copy(), Y.B.copy(); dD.data = pt(dD.data); dB.data = pt(dB.data); V = Y.D @ Ur; dV = dD @ Ur; dF = pt(Y.F); dG = pt(Y.G); t = [pt(Y.D0), -dF.T @ Ur, V.T @ dV, Ps.f().T @ (dB @ Ur - dG)]; t = [t[0]] + [x + x.T for x in t[1:]]; out.append([nr(sum(t)) / s.n] + [nr(x) / s.n for x in t])
        res['reference']['data_rounding'] = out                             # total, then lift, load, energy rows, volume rows
    def direct(s, U, P):
        """a code's own direct solve against the reference: its own kind of read (D U), the exact read, rows left, energy error"""
        E = s.Y.Ed(U); q = (s.Y.E(U) - s.E).f(); r = s.Y.rows(U).f(); return dict(double=float(nr(sy(E) - s.Ds) / s.n), exact=float(nr(q) / s.n), exact_ends=[float(x) for x in ev(q) / s.n], rows=float((nr(r, axis=0) / nr(s.Y.G, axis=0)).max()), errK=float((nr(s.Y.D @ (U - s.Us.f()), axis=0) / s.u).max()))
    def read(s, U, Ec, KU, rc):
        """U a double iterate; Ec the code's own read, KU its own K U, rc its own rows left"""
        Y = s.Y; n = s.n; X = U.T @ KU; Ex = Y.E(U); r = Y.rows(U); t = tm(s.Ps, r); T = (t + t.T); dx = (Ex - s.E).f(); dl = ((Ex + T) - s.E).f(); gn = nr(Y.G, axis=0); V = Y.D @ U; Vr = V[::-1]; f = Y.F[::-1].T @ U[::-1]; XK = U.T @ (s.K @ U); EK = Y.D0 - Y.F.T @ U - U.T @ Y.F + XK; Eb = Y.D0 - f - f.T + Vr.T @ Vr; e = U - s.Us.f()
        d = lambda A: [float(x) for x in ev(A) / n]
        return dict(under_double=max(0., -d(Ec - s.Ds)[0]), under_exact=max(0., -d(dx)[0]), under_exact_rowterm=max(0., -d(dl)[0]), rho=float(nr(X - X.T) / 2 / n), formedK_asym=float(nr(XK - XK.T) / 2 / n), formedK_error=float(nr((DD(EK) - Ex).f()) / n), formedK_under=max(0., -d(EK - s.Ds)[0]), other_order=float(nr(Ec - Eb) / n), read_error=float(nr(((DD(Ec) - Ex)).f()) / n), rows=float((nr(rc, axis=0) / gn).max()), rows_exact=float((nr(r.f(), axis=0) / gn).max()), row_term=float(nr(T.f()) / n), errK=float((nr(Y.D @ e, axis=0) / s.u).max()), over=d(dx)[1],
                    ds6_double=d(Ec - s.Ds), ds6_exact=d(dx), ds6_exact_rowterm=d(dl), ds6_read=d((DD(Ec) - Ex).f()), ds6_row_term=d(T.f()))
    def control(s, U, Z, w, Ecode, K, rows):
        """(a) out of the rows along Z (motion 0) so that the exact drag falls by 1e-10; (b) inside the rows along w with energy 1e-10"""
        Y = s.Y; n = s.n; E0 = Y.E(U); o = {}; base = s.read(U, Ecode(U), K(U), rows(U)); keep = ('under_double', 'under_exact', 'under_exact_rowterm', 'rho', 'rows', 'rows_exact', 'over')
        V = Y.D @ U; b = 2 * float((V[:, :1] * (Y.D @ Z)).sum() - (Y.F[:, :1] * Z).sum()); q = float(((Y.D @ Z)**2).sum()); y = 1e-10 * n; t = -2 * y / (b + np.sign(b) * np.sqrt(max(b * b - 4 * q * y, 0.)))
        for nm, W, t_ in (('undershoot', Z, t), ('inside', w, np.sqrt(y / float(((Y.D @ w)**2).sum())))):
            U1 = U.copy(); U1[:, :1] += t_ * W; m = s.read(U1, Ecode(U1), K(U1), rows(U1)); dE = (Y.E(U1) - E0).f(); o[nm] = dict(exact_change_diag=float(dE[0, 0] / n), exact_change=[float(x) for x in ev(dE) / n], step=float(t_), step_rows=float(nr(t_ * (Y.B @ W)) / nr(Y.G[:, 0])), **{k: m[k] for k in keep})
        o['base'] = {k: base[k] for k in keep}; return o
