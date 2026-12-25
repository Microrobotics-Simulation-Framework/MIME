"""Is the slow solve rounding or the splitting? The same two-level steps in 80-bit arithmetic on the shifted matrix S + 1e-15 I.
python longp.py out.json scene gap h k / ..."""
import sys, json, time, numpy as np, scipy.sparse as sp
import steps as st
from scenes import make
from run1 import POSE
from form import Form
LD = np.longdouble


def chol(A):
    A = A.copy(); n = len(A)
    for i in range(n):
        A[i, i] = np.sqrt(A[i, i]); A[i + 1:, i] /= A[i, i]; A[i + 1:, i + 1:] -= A[i + 1:, i, None] * A[i + 1:, i]
    return np.tril(A)


def inv(A):
    L = chol(A); n = len(L); X = np.eye(n, dtype=LD)
    for i in range(n): X[i] = (X[i] - L[i, :i] @ X[:i]) / L[i, i]
    return X.T @ X


def one(a, sh=1e-15):
    name, g, h, k = a[0], float(a[1]), float(a[2]), int(a[3]); t = time.time(); ang, s_ = POSE['1']; sc, _ = make(name, g); F = Form(sc.placed(ang, s_), h, k).build(8); A = F.K.tocsr()
    lo2 = np.floor(F.lo / 2).astype(int); hi2 = np.ceil(F.hi / 2).astype(int); P = st.prolong(F, lo2, hi2[1] - lo2[1] + 2, hi2[0] - lo2[0] + 2)
    fr = np.arange(3, F.N); d = A.diagonal(); fr = fr[d[fr] > 1e-30 * d.max()]; D = 1 / np.sqrt(d[fr]); S = np.asarray((sp.diags(D) @ A[fr][:, fr] @ sp.diags(D)).todense(), LD); S = (S + S.T) / 2; n = len(fr)
    e0 = float(np.linalg.eigvalsh(S.astype(float))[0]); S[np.diag_indices(n)] += LD(sh) + 4 * max(0., -e0)
    B = -np.asarray((sp.diags(D) @ A[fr][:, np.arange(3)]).todense()).astype(LD); iv = -np.ones(F.N, int); iv[fr] = np.arange(n); pat = []
    for i in range(F.nx - 2):
        for j in range(F.ny - 2):
            q = np.array([(i + a) * F.ny + j + b for a in range(3) for b in range(3)]); q = iv[F.nl + (q[:, None] * F.nf + np.arange(F.nf)).ravel()]; q = q[q >= 0]
            if len(q): pat.append((q, inv(S[np.ix_(q, q)])))
    Q = np.asarray((sp.diags(1 / D) @ P[fr]).todense()).astype(LD); Q = Q[:, np.abs(Q).sum(0) > 0]; Ac = Q.T @ (S @ Q); dc = 1 / np.sqrt(np.diag(Ac)); Q = Q * dc; Ci = inv(Ac * dc * dc[:, None] + LD(1e-17) * np.eye(len(Ac), dtype=LD)); SQ = S @ Q
    def M(y):
        z = Q @ (Ci @ (Q.T @ y)); r = y - S @ z; w = np.zeros_like(y)
        for q, c in pat: w[q] += c @ r[q]
        return z + w - Q @ (Ci @ (SQ.T @ w))
    Si = inv(S); X = Si @ B; A0 = A[:3][:, :3].toarray(); fs = np.diag(A0 - (X.T @ B).astype(float)); out = []
    for m in range(3):
        x = np.zeros(n, LD); r = B[:, m].copy(); z = M(r); p = z.copy(); rz = r @ z; L = [[None, None] for _ in range(3)]
        for it in range(1, 201):
            y = S @ p; al = rz / (p @ y); x += al * p; r -= al * y; z = M(r); rn = r @ z; p = z + rn / rz * p; rz = rn; dl = x - X[:, m]
            e = float(np.sqrt(abs(dl @ (S @ dl)) / fs[m])); f = float((np.abs(B.T @ dl) / np.sqrt(fs * fs[m])).max())
            for c, tol in enumerate((1e-3, 1e-6, 1e-8)):
                if f < tol and L[c][0] is None: L[c][0] = it
                if e < tol and L[c][1] is None: L[c][1] = it
            if L[2][0] and L[2][1]: break
        out.append(L)
    return dict(name=name, g=g, h=h, k=k, n=n, shift=float(sh) + 4 * max(0., -e0), steps=out, last=[f, e], t=round(time.time() - t, 1))


f = open(sys.argv[1], 'a')
for c in ' '.join(sys.argv[2:]).split('/'):
    try: r = one(c.split())
    except Exception as e: import traceback; r = dict(case=c, error=traceback.format_exc()[-500:])
    f.write(json.dumps(r) + '\n'); f.flush(); print(json.dumps(r), flush=True)
