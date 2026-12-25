"""Conjugate steps with overlapping patches and a coarse lattice (nested splines, same gap functions).
python steps.py out.json scene gap h k pose alpha / ...   alpha: mass term (density h^2 / (viscosity dt)), 0 = steady"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl
from scenes import make
from run1 import POSE
from form import Form, worst


def prolong(F, lo2, ny2, nx2):
    """coarse splines (spacing 2 h) in the fine ones; same lattice factors."""
    I, J, V = [], [], []; w = np.array([1, 3, 3, 1]) / 4; nf = F.nf
    for a in range(nx2):
        for b in range(ny2):
            for i in range(4):
                for j in range(4):
                    # coarse spline centred at box c = lo2 - 1 + a covers fine boxes 2c-1 .. 2c+2
                    p = 2 * (lo2[0] - 1 + a) - 1 + i - (F.lo[0] - 1); q = 2 * (lo2[1] - 1 + b) - 1 + j - (F.lo[1] - 1)
                    if 0 <= p < F.nx and 0 <= q < F.ny: I.append(p * F.ny + q); J.append(a * ny2 + b); V.append(w[i] * w[j])
    P = sp.csr_matrix((V, (I, J)), (F.nx * F.ny, nx2 * ny2)); return sp.block_diag([sp.eye(F.nl), sp.kron(P, sp.eye(nf))], format='csr')


def fac(M, r=1e-14):
    n = len(M)
    while True:
        try: return sl.cho_factor(M + r * np.eye(n), lower=True, check_finite=False)
        except sl.LinAlgError: r *= 10


def one(a):
    name, g, h, k, pose, alpha = a[:6]; rp = float(a[6]) if len(a) > 6 else 1e-10; wd = int(a[7]) if len(a) > 7 else 3; t = time.time(); g, h, k, alpha = float(g), float(h), int(k), float(alpha); ang, sh = POSE[pose]
    sc, _ = make(name, g); F = Form(sc.placed(ang, sh), h, max(k, 1), plain=k == 0).build(8, mass=alpha > 0); A = F.K + (alpha / h ** 2 * F.M if alpha else 0); A = A.tocsr()
    lo2 = np.floor(F.lo / 2).astype(int); hi2 = np.ceil(F.hi / 2).astype(int); P = prolong(F, lo2, hi2[1] - lo2[1] + 2, hi2[0] - lo2[0] + 2)
    nt = 3 * F.nb; free = np.arange(nt, F.N); d = A.diagonal(); free = free[d[free] > 1e-30 * d.max()]; D = 1 / np.sqrt(d[free]); S = (sp.diags(D) @ A[free][:, free] @ sp.diags(D)).tocsr()
    B = -np.asarray((sp.diags(D) @ A[free][:, np.arange(nt)]).todense()); n = len(free); r = dict(name=name, g=g, h=h, k=k, pose=pose, alpha=alpha, n=n, rp=rp, wd=wd)
    Sd = None
    if n < 11000: Sd = S.toarray()
    if n < 3600:
        e = sl.eigvalsh(Sd); r['cond'] = [e[0], e[-1], int((e < 1e-12 * e[-1]).sum()), int((e < 1e-6 * e[-1]).sum())]
        inv_ = -np.ones(F.N, int); inv_[free] = np.arange(n); W = np.eye(n)
        for q in range(F.nx * F.ny):
            b = inv_[F.nl + q * F.nf + np.arange(F.nf)]; b = b[b >= 0]
            if len(b): v, Y = sl.eigh(Sd[np.ix_(b, b)]); W[np.ix_(b, b)] = Y / np.sqrt(np.maximum(v, 1e-13 * v[-1]))
        e = sl.eigvalsh(W.T @ Sd @ W); r['cond_node'] = [e[0], e[-1], int((e < 1e-12 * e[-1]).sum()), int((e < 1e-6 * e[-1]).sum())]
    # exact answer
    if Sd is not None: c = fac(Sd); ex = lambda y: sl.cho_solve(c, y)
    else:
        import scipy.sparse.linalg as sla
        lu = sla.splu((S + 1e-14 * sp.eye(n)).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); ex = lu.solve
    X = ex(B)
    for _ in range(6): X += ex(B - S @ X)
    A0 = A[np.arange(nt)][:, np.arange(nt)].toarray(); R0 = A0 - X.T @ (S @ X); fs = np.diag(R0)
    # patches of 3 x 3 splines
    inv = -np.ones(F.N, int); inv[free] = np.arange(n); pat = []
    for i in range(F.nx - wd + 1):
        for j in range(F.ny - wd + 1):
            q = np.array([(i + a) * F.ny + j + b for a in range(wd) for b in range(wd)]); q = inv[F.nl + (q[:, None] * F.nf + np.arange(F.nf)).ravel()]; q = q[q >= 0]
            if len(q): pat.append((q, fac(S[q][:, q].toarray(), rp)))
    Q = sp.diags(1 / D) @ P[free]; Q = Q[:, np.flatnonzero(np.asarray(abs(Q).sum(0)).ravel() > 0)]; Ac = (Q.T @ S @ Q).tocsr(); dc = Ac.diagonal(); kc = dc > 1e-30 * dc.max(); Q = Q[:, kc] @ sp.diags(1 / np.sqrt(dc[kc])); Ac = (Q.T @ S @ Q)
    cc = fac(Ac.toarray(), rp); r['coarse'] = Ac.shape[0]
    co = lambda y: Q @ sl.cho_solve(cc, Q.T @ y, check_finite=False)
    def sm(y):
        z = np.zeros_like(y)
        for q, c in pat: z[q] += sl.cho_solve(c, y[q], check_finite=False)
        return z
    def two(y):
        z = co(y); w = sm(y - S @ z); return z + w - co(S @ w)
    def one_(y): return sm(y)
    for nm, M, mx in (('diag', lambda y: y, 10), ('two', two, 600)):
        out = []
        for m in range(min(nt, 3)):
            b = B[:, m]; x = np.zeros(n); q = b.copy(); z = M(q); p = z.copy(); rz = q @ z; nf = ne = None; L = [[None, None] for _ in range(3)]; E0 = X[:, m] @ (S @ X[:, m]); hist = []
            for it in range(1, mx + 1):
                y = S @ p; al = rz / (p @ y); x += al * p; q -= al * y; z = M(q); rn = q @ z; p = z + rn / rz * p; rz = rn
                if it % (10 if nm == 'diag' else 1) == 0:
                    dl = x - X[:, m]; e = np.sqrt(abs(dl @ (S @ dl)) / fs[m]); Fe = np.abs((-(B.T @ x) + A0[:, m]) - R0[:, m]) / np.sqrt(fs * fs[m]); Fe = Fe.max(); hist.append((it, e, Fe))
                    for a_, tol in enumerate((1e-3, 1e-6, 1e-8)):
                        if Fe < tol and L[a_][0] is None: L[a_][0] = it
                        if e < tol and L[a_][1] is None: L[a_][1] = it
                    if Fe < 1e-8 and nf is None: nf = it
                    if e < 1e-8 and ne is None: ne = it
                    if nf and ne: break
            out.append([nf, ne, float(hist[-1][1]), float(hist[-1][2]), L])
        r[nm] = out
    r['t'] = round(time.time() - t, 1); return r


if __name__ == '__main__':
    f = open(sys.argv[1], 'a')
    for c in ' '.join(sys.argv[2:]).split('/'):
        try: r = one(c.split())
        except Exception as e: import traceback; r = dict(case=c, error=traceback.format_exc()[-500:])
        f.write(json.dumps(r, default=float) + '\n'); f.flush(); print(json.dumps(r, default=float), flush=True)
