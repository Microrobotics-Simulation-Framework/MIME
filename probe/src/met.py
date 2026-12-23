"""met.py (S3F): row metrics (what the iteration divides the rows by) and block arrangements. None changes a row or the solution; each is a fixed linear SPD map on the rows.
 alive : S3E's (lf.metric_alive): per leaf (B Z B')^-1, Z the inverse of H on the unknowns alive on the leaf. The CONTROL of every device here."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sla
import fd, lf

def blockmp(S, Rb): return lambda p: S.proj(np.einsum('cij,cj->ci', Rb, S.proj(p).reshape(-1, 4)).ravel())

def make(name, S, Lf, r):
    if name == 'alive':
        Rb, nmax = lf.metric_alive(S, Lf); return blockmp(S, Rb), dict(nmax=int(nmax))
    raise ValueError(name)

def tri(kind, Lf, S, cyc, mp):
    """the inverse of a block arrangement for the saddle system [H B'; B 0], C^ = the inverse of the row metric, H^ = the inverse of the cycle:
    diag: [H^ 0; 0 C^] (MINRES's); upper: [H^ B'; 0 -C^]; lower: [H^ 0; B -C^] (one cycle each); sym: [I 0; B H^-1 I][H^ 0; 0 -C^][I H^-1 B'; 0 I] (two cycles)."""
    Bt = lambda p: Lf.Bt @ S.proj(p); B = lambda u: S.proj(Lf.B @ u)
    if kind == 'diag': return lambda v: [cyc(v[0]), mp(v[1])]
    if kind == 'upper':
        def f(v): p = -mp(v[1]); return [cyc(v[0] - Bt(p)), p]
        return f
    if kind == 'lower':
        def f(v): u = cyc(v[0]); return [u, mp(B(u) - v[1])]
        return f
    if kind == 'sym':
        def f(v): u = cyc(v[0]); p = mp(B(u) - v[1]); return [u - cyc(Bt(p)), p]
        return f
    raise ValueError(kind)
