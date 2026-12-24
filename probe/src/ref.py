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
    def refine(s, solve, rounds, U=None, P=None, tol=1e-24, log=None, wt=None):
        """wt = (weights of the velocity rows, of the volume rows): corrections are then combined (GCR, column by column) so that a mode the solver's shift leaves slow is taken out; residuals stay double-double"""
        Zs = []
        U = DD(np.zeros_like(s.F)) if U is None else DD(U); P = DD(np.zeros_like(s.G)) if P is None else DD(P); h = []; Eo = None; fn = nr(s.F, axis=0); gn = nr(s.G, axis=0)
        for it in range(rounds + 1):
            ru, rp = s.resid(U, P); E = s.E(U); q = dict(ru=float((nr(ru.f(), axis=0) / fn).max()), rp=float((nr(rp.f(), axis=0) / gn).max()), dE=float(nr((E - Eo).f()) / nr(E.f())) if Eo is not None else None, D=E.f().tolist()); Eo = E; h.append(q)
            if log: log(it, {k: q[k] for k in ('ru', 'rp', 'dE')})
            if it == rounds or (it > 2 and max(h[-1]['dE'], h[-2]['dE']) < tol and max(q['ru'], q['rp']) < 1e-18): break         # small corrections alone prove nothing: the residuals must be down too
            du, dp = solve(ru.f(), rp.f()); du, dp = (du, dp) if wt is None else s.gcr(Zs, du, dp, ru.f(), rp.f(), wt); U = U + du; P = s.pj(P + dp)
        return U, P, h
    def gcr(s, Zs, du, dp, ru, rp, wt):
        pj = lambda v: s.pj(v).f(); dp = pj(dp); q = np.vstack([wt[0] * (s.Dt @ (s.D @ du) + s.Bt @ dp), wt[1] * pj(s.B @ du)]); z = np.vstack([du, dp])
        for _ in range(2):
            for y, p in Zs: c = np.einsum('ij,ij->j', p, q); q = q - p * c; z = z - y * c
        t = nr(q, axis=0); q = q / t; z = z / t; Zs.append((z, q)); r = np.vstack([wt[0] * ru, wt[1] * rp]); o = 0 * z
        for y, p in Zs: c = np.einsum('ij,ij->j', p, r); o += y * c; r = r - p * c           # over the old directions too: their images are only good to the doubles' rounding
        return o[:len(du)], o[len(du):]
