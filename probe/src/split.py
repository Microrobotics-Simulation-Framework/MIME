"""Rate of a splitting measured free of rounding, in an orthonormal basis of the whole space.
python split.py out.json "scene gap h k pose / ..." """
import sys, json, time, numpy as np, scipy.linalg as sl
import flat
from sq import scene


def orth(X):
    """orthonormal basis of the columns (all kept; the ridge makes them independent)."""
    c = np.sqrt((X ** 2).sum(0)); return np.linalg.qr(X[:, c > 0] / c[c > 0])[0]


def tiles(s, t, ov):
    x, y = s.ix, s.iy; f = s.node >= 0; out = []
    for a in range(0, s.F.nx, t):
        for b in range(0, s.F.ny, t):
            o = np.flatnonzero(f & (x >= a) & (x < a + t) & (y >= b) & (y < b + t))
            e = np.flatnonzero(f & (x >= a - ov) & (x < a + t + ov) & (y >= b - ov) & (y < b + t + ov))
            if len(o): out.append((o, e, a, b))
    return out


def modes(s, o, a, b, t, rho):
    """tile functions against all others on the boxes the tile touches: sine^2 of the angles, and the tile's combinations."""
    L = [l for l in s.loc if a - 2 <= l[0] < a + t and b - 2 <= l[1] < b + t]; pos = np.unique(np.concatenate([l[2] for l in L])); n = len(pos); m = sum(len(l[3]) for l in L)
    A = np.zeros((m + n, n)); r = 0
    for l in L: A[r:r + len(l[3]), np.searchsorted(pos, l[2])] = l[3]; r += len(l[3])
    A[m:] = np.sqrt(rho) * np.eye(n); io = np.searchsorted(pos, o); ih = np.setdiff1d(np.arange(n), io)
    U, T = np.linalg.qr(A[:, io]); H = orth(A[:, ih]); W = U - H @ (H.T @ U); W -= H @ (H.T @ W); _, sv, V = np.linalg.svd(W, full_matrices=False)
    return sv ** 2, sl.solve_triangular(T, V.T)


def run(P, f, fs, mx=1000):
    """steps to 1e-3, 1e-6, 1e-8 of the force and of the field (worst motion)."""
    F = [0] * 3; E = [0] * 3; tol = (1e-3, 1e-6, 1e-8)
    for m in range(min(3, f.shape[1])):
        r = f[:, m].copy(); p = 0; rz = 1; L = [[None] * 3, [None] * 3]
        for it in range(1, mx + 1):
            z = P(r); rn = r @ z; p = z + rn / rz * p if it > 1 else z; rz = rn; al = rn / (p @ p); r = r - al * p
            e = np.sqrt(r @ r / fs[m]); g = np.abs(f.T @ r / np.sqrt(fs * fs[m])).max()
            for i, x in enumerate(tol):
                if L[0][i] is None and g < x: L[0][i] = it
                if L[1][i] is None and e < x: L[1][i] = it
            if L[0][2] and L[1][2]: break
        for i in range(3):
            F[i] = None if F[i] is None or L[0][i] is None else max(F[i], L[0][i]); E[i] = None if E[i] is None or L[1][i] is None else max(E[i], L[1][i])
    return F, E


def one(a, rho=1e-24):
    name, g, h, k, pose = a[:5]; g, h = float(g), float(h); t0 = time.time(); fl = k[0] == 'f'; s = flat.scene(name, g, h, k[1:], pose) if fl else scene(name, g, h, int(k), pose); r = dict(name=name, g=g, h=h, k=k, pose=pose, n=s.n, np=s.np)
    A, B = s.dense(); n = s.n; ta = time.time(); r['rho'] = {}
    R0 = np.linalg.qr(np.hstack([A, B]), mode='r'); R = R0[:, :n]; b = R0[:, n:]                     # orthogonal cut to n + nt rows
    sv = np.linalg.svd(R, compute_uv=False); r['sv'] = [sv[0], sv[-1]] + [int((sv < x * sv[0]).sum()) for x in (1e-12, 1e-10, 1e-8, 1e-6, 1e-3)]
    for q in (1e-28, 1e-24, 1e-20, 1e-16):
        Rq = np.linalg.qr(np.vstack([np.hstack([R, b]), np.sqrt(q) * np.eye(n, n + b.shape[1])]), mode='r'); r['rho']['%g' % q] = (Rq[n:, n:].T @ Rq[n:, n:]).tolist()
        if q == rho: Rk = Rq[:n, :n]; f = -Rq[:n, n:]; Fo = Rq[n:, n:].T @ Rq[n:, n:]
    fs = np.diag(Fo); R = Rk
    print('ref', r['n'], round(time.time() - ta), 's', r['sv'], [np.trace(np.array(v)) / np.trace(Fo) - 1 for v in r['rho'].values()], flush=True)
    r['diag'] = run(lambda x: R @ (R.T @ x), f, fs, 1000)
    r['F'] = Fo.tolist()
    if len(a) > 5 and a[5] == 'f': r['t'] = round(time.time() - t0); return r
    gl = np.flatnonzero(s.node < 0); Qg = orth(R @ s.prolong().toarray())
    def study(nm, pats, C, nc):
        Q = [orth(R[:, e]) for e in pats] + [C]; M = np.zeros((n, n))
        for q in Q: M += q @ q.T
        e = np.linalg.eigvalsh(M); st = run(lambda x: M @ x, f, fs, 400); r[nm] = dict(nc=nc, lo=e[0], lo5=e[:5].tolist(), hi=e[-1], steps=st, stored=int(sum(len(p) * (len(p) + 1) // 2 for p in pats)) / n); print(nm, nc, '%.2e %.1f' % (e[0], e[-1]), st, round(r[nm]['stored']), flush=True)
    pw = lambda w: [np.flatnonzero((s.node >= 0) & (s.ix >= a) & (s.ix < a + w) & (s.iy >= b) & (s.iy < b + w)) for a in range(s.F.nx - w + 1) for b in range(s.F.ny - w + 1)]
    ne = lambda L: [p for p in L if len(p)]
    study('p1', ne(pw(1)), Qg, Qg.shape[1]); study('p2', ne(pw(2)), Qg, Qg.shape[1]); study('p3', ne(pw(3)), Qg, Qg.shape[1])
    r['F'] = Fo.tolist()
    if fl or (len(a) > 5 and a[5] == 's'): r['t'] = round(time.time() - t0); return r
    if n < 2000: study('p5', ne(pw(5)), Qg, Qg.shape[1])
    for t, ov in ((1, 1), (2, 1), (3, 1), (4, 1), (3, 0)):
        T = tiles(s, t, ov); md = [modes(s, o, a, b, t, rho) for o, e, a, b in T]
        for tau in ((.1, .01) if t != 2 else (.3, .1, .03, .01)):
            cols = [R[:, gl]] + [R[:, o] @ v[:, l < tau] for (o, _, _, _), (l, v) in zip(T, md)]; C = np.hstack(cols)
            study('t%d_%d_%g' % (t, ov, tau), [e for _, e, _, _ in T], orth(C), C.shape[1])
            if tau == .01: study('t%d_%d_%g+g' % (t, ov, tau), [e for _, e, _, _ in T], orth(np.hstack([C, Qg])), C.shape[1] + Qg.shape[1])
    r['t'] = round(time.time() - t0); return r


if __name__ == '__main__':
    fo = open(sys.argv[1], 'a')
    for c in ' '.join(sys.argv[2:]).split('/'):
        print(c, flush=True)
        try: r = one(c.split())
        except Exception: import traceback; r = dict(case=c, error=traceback.format_exc()[-800:]); print(r['error'])
        fo.write(json.dumps(r, default=float) + '\n'); fo.flush()
