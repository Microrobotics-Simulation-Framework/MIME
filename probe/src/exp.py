"""Arms: python exp.py CASE key=value ... ; one JSON line a run on standard output."""
import sys, json, time, itertools
import numpy as np
from mesh import *
from form import *
from ref import verlet


KB = 1.0                                                 # bulk number of the law


def line(x, a, b): d = x[b] - x[a]; return np.arctan2(d[1], d[0])
def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


def meas(case, x, aux):
    if case == 'b':
        l, r, c = x[aux[0]], x[aux[1]], x[aux[2]]; t = (r - l) / np.hypot(*(r - l)); d = c - (l + r) / 2
        return t[0] * d[1] - t[1] * d[0]
    if case == 'c':                                   # core's turn against the rim's
        X, core, rim, m = aux; f = lambda n: np.arctan2((X[n][:, 0] * y[n][:, 1] - X[n][:, 1] * y[n][:, 0]).sum(), (X[n] * y[n]).sum())
        y = x - x[rim].mean(0); a = f(rim); y = x - x[core].mean(0); return wrap(f(core) - a)
    if case == 'd': return wrap(line(x, aux[2], aux[3]) - line(x, aux[0], aux[1]))
    m = aux[3]; S = np.einsum('i,ia,ib', m, x, x); return np.linalg.eigvalsh(S)[0]


def om1(X, T, k=1.0):
    B = Body(X, T, -np.ones(len(T), int), [1.0], 'M', 'lin', k); W = B.law; W.start(B.K); H = W.major(B.K)[2]
    K = (B.Grad.T @ sp.block_diag(H) @ B.Grad).toarray(); w = 1 / np.sqrt(np.repeat(B.m, 2)); e, V = np.linalg.eigh(K * np.outer(w, w))
    return np.sqrt(np.maximum(e[:8], 0)), (V * w[:, None])[:, 3].reshape(-1, 2)


def setup(case, soft, form, law, dt, spin=0.5, arm='mid', passes=60, dtype=np.float64, cor=True, el=False):
    """returns a body with its start state, and the numbers meas needs"""
    if case == 'a':
        X, T, ring, rim = disc(6, 1.0, 0.6 if el else 1.0); part = -np.ones(len(T), int); soft = soft[:1]
    if case == 'b': X, T, col, ny = bar(1.0, 0.05, 40, 2); part = -np.ones(len(T), int); soft = soft[:1]
    if case == 'c': X, T, ring, rim = disc(6); part = np.where(ring <= 3, 0, -1)
    if case == 'd': X, T, col, ny = bar(3.0, 0.3, 24, 3); part = np.where(col < 8, 0, np.where(col < 16, -1, 1)); soft = list(soft[:2]) + [soft[1]]
    B = Body(X, T, part, soft, form, law, KB, dt, passes, arm, dtype, cor); X = B.X.astype(float); m = B.m.astype(float); v = spin * jr(X)
    if case == 'a': v = v + 0.2 * X * [1, -1]; aux = (X, None, rim, m)
    if case == 'b': aux = (1, len(X) - 2, len(X) // 2); aux = (1, len(X) - 2, 20 * 3 + 1)
    if case == 'c':
        core = np.unique(T[part == 0]); v[core] += 0.4 * jr(X[core]) + [0.1, 0]; aux = (X, core, rim, m)
    if case == 'd':
        v = v + np.stack([0 * X[:, 0], 0.15 * np.maximum(np.abs(X[:, 0]), 0.0)], 1); j = lambda i: i * 4 + 1; aux = (j(0), j(8), j(16), j(24))
        for p in (0, 1):
            nd = np.unique(T[part == p]); xm = np.average(X[nd], axis=0, weights=m[nd]); s = 1 if p else -1
            v[nd] = spin * jr(X[nd]) + 0.15 * s * jr(X[nd] - xm) + [0, 0.15 * abs(xm[0])]
    if case == 'b':
        if law == 'X': B.law.kind = 'N'                 # same steady shape, convex road to it
        w, V = om1(X, T, KB); V = V / V[aux[0], 1]; B.w1 = w[3]; B.V = V
        B.set(v); I = B.I()
        for it in range(60):                          # steady shape at the wanted spin
            B.L = spin * B.I(); B.dt = 1.0; q = B.step(relax=True)
            if np.abs(q).max() < 1e-14: break
        B.law.kind = law; B.L = spin * B.I(); B.dt = dt; B.angle = 0.0; v = spin * jr(B.r) + 0.05 * B.w1 * V
        B.set(v)
    else: B.set(v)
    B.v0 = v
    return B, X, T, part, soft, aux


def go(B, case, aux, n, every=1, spec=0):
    e = [B.energy()]; ms = [meas(case, B.world()[0], aux)]; t0 = time.time(); Lw = []; me = []; big = 0
    x0, v0 = B.world(); L0 = float((B.m[:, None] * jr(x0) * v0).sum()); fail = ''
    for i in range(1, n + 1):
        try: B.step()
        except Exception as ex: K = B.strains(); p, q = pq(1.0 * TR + B.law.r[:, None] * K); fail = f'{type(ex).__name__} at {i}, least det {(p - q).min():.1e}'; break
        e.append(B.energy())
        if i % every == 0:
            x, v = B.world(); ms.append(meas(case, x, aux)); Lw.append(abs(float((B.m[:, None] * jr(x) * v).sum()) / L0 - 1))
        if spec and i % spec == 0: me.append(B.spectrum())
        if not np.isfinite(sum(e[-1])): fail = f'not finite at {i}'; break
    E = np.array(e); S = E.sum(1); done = len(E) - 1; r = {}
    if done == 0: return dict(fail=fail, steps=0), np.array(ms)
    r.update(up=float(np.diff(S).max() / S[0]), nup=int((np.diff(S) > 1e-12 * S[0]).sum()), kept=float(S[-1] / S[0]), Lerr=max(Lw) if Lw else None,
             newton=B.log['newton'] / max(done, 1), passes=B.log['passes'] / max(done, 1), maxpass=B.log['maxpass'], steps=done, tie=B.log.get('tie', 0), fail=fail, sec=round(time.time() - t0, 1))
    if me: me = np.array(me); r.update(mineig=float(me[:, 0].min()), cond=float((me[:, 3] / me[:, 2]).max()), asym=float(me[:, 4].max()))
    return r, np.array(ms)


def out(**k): print(json.dumps(k, default=lambda o: float(o) if np.ndim(o) == 0 else [float(u) for u in np.ravel(o)]), flush=True)
