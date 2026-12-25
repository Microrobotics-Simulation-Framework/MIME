"""ref.py: the reference. min |D U|^2 - 2 F'U + D0 with pj B U = pj G, the stored doubles taken as exact; residuals, drag and rows in double-double; corrections from any double-precision solver."""
import numpy as np
from dd import DD, mv, tm, Proj
nr = np.linalg.norm
class System:
    def __init__(s, D, B, F, G, D0, one): s.D = D.tocsr(); s.Dt = s.D.T.tocsr(); s.B = B.tocsr(); s.Bt = s.B.T.tocsr(); s.F, s.G, s.D0 = np.ascontiguousarray(F), np.ascontiguousarray(G), D0; s.pj = Proj(one)
    def E(s, U):
        V = mv(s.D, U); c = tm(s.F, U); return (DD(s.D0) - c - c.T) + tm(V, V)
    def rows(s, U): return s.pj(mv(s.B, U) - s.G)                         # pj(B U - G)
    def Ed(s, U): V = s.D @ U; return s.D0 - s.F.T @ U - U.T @ s.F + V.T @ V
    def resid(s, U, P): return DD(s.F) - mv(s.Dt, mv(s.D, U)) - mv(s.Bt, s.pj(P)), -s.rows(U)
    def refine(s, solve, rounds, U=None, P=None, tol=1e-24, log=None):
        U = DD(np.zeros_like(s.F)) if U is None else DD(U); P = DD(np.zeros_like(s.G)) if P is None else DD(P); h = []; Eo = None; fn = nr(s.F, axis=0); gn = nr(s.G, axis=0)
        for it in range(rounds + 1):
            ru, rp = s.resid(U, P); E = s.E(U); q = dict(ru=float((nr(ru.f(), axis=0) / fn).max()), rp=float((nr(rp.f(), axis=0) / gn).max()), dE=float(nr((E - Eo).f()) / nr(E.f())) if Eo is not None else None, D=E.f().tolist()); Eo = E; h.append(q)
            if log: log(it, {k: q[k] for k in ('ru', 'rp', 'dE')})
            if it == rounds or (it > 2 and max(h[-1]['dE'], h[-2]['dE']) < tol and max(q['ru'], q['rp']) < 1e-18): break         # small corrections alone prove nothing: the residuals must be down too
            du, dp = solve(ru.f(), rp.f()); h[-1]['step'] = float((nr(s.D @ du, axis=0) / np.maximum(nr(s.D @ (U.f() + du), axis=0), 1e-300)).max()); U = U + du; P = s.pj(P + dp)
        return U, P, h
