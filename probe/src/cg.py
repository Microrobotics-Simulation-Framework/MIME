"""cg.py: conjugate gradients for the core: plain diagonal scaling, or every body's own block (and the room's) factored. Changes no answer."""
import numpy as np, step as st
def cg(A, b, pre, tol=1e-10, most=40000):
    x = np.zeros_like(b); r = b.copy(); z = pre(r); p = z.copy(); rz = r@z; n0 = np.linalg.norm(b)
    for k in range(1, most+1):
        q = A@p; e = p@q
        if not e > 0: raise st.Stop('a search direction has no energy')
        a = rz/e; x += a*p; r -= a*q
        if np.linalg.norm(r) < tol*n0: return x, k
        z = pre(r); g = r@z; p = z+g/rz*p; rz = g
    return x, most
def blocks(F, A, fr):
    """the improvement: own blocks, factored; constants and free speeds by their diagonal. fr: the unknown amounts, sorted."""
    d = A.diagonal(); own = np.zeros(F.n, bool); parts = []; pos = np.full(F.n, -1); pos[fr] = np.arange(len(fr)); done = np.ones(len(fr), bool)
    for num in F.num: i = pos[num[num >= 0]]; i = np.sort(i[i >= 0]); parts.append((i, st.factor(A[i][:, i], True))); done[i] = False
    def pre(r):
        z = np.where(done, r/d, 0.)
        for i, f in parts: z[i] = np.ravel(f(r[i]))
        return z
    return pre
def compare(F, A, L, told, val):
    A = A.tocsr(); fr = np.setdiff1d(np.arange(F.n), told); x = np.zeros(F.n); x[told] = val; b = (L-A@x)[fr]; B = A[fr][:, fr].tocsr(); d = B.diagonal(); f = st.factor(B, True); y = np.ravel(f(b)); f.free(); o = {}; E = A[told][:, fr]
    for n, pre in (('plain', lambda r: r/d), ('own blocks', blocks(F, B, fr))): z, k = cg(B, b, pre); o[n] = dict(steps=k, off=float(abs(E@(z-y)).max()/max(abs(E@y+A[told][:, told]@val-L[told]).max(), 1e-300)))
    return o
