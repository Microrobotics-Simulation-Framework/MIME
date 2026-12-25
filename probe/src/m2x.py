"""The 2-D model with the SET-UP in extended precision too: the small eigen and singular value problems by mpmath (30 digits),
everything else in long double. python m2x.py OUT: the weak-join sweep, base and fix, set-up and loop both extended,
beside the double set-up with a double loop."""
import json, sys
import numpy as np
import mpmath as mp
import m2d, run2
from m2d import Mesh, Level, interp, assemble

LD = np.longdouble
mp.mp.dps = 30
tomp = lambda A: mp.matrix([[mp.mpf(float(x)) + mp.mpf(float(x - LD(float(x)))) for x in row] for row in A])
told = lambda M, r, c: np.array([[LD(float(M[i, j])) + LD(float(M[i, j] - mp.mpf(float(M[i, j])))) for j in range(c)] for i in range(r)], LD).reshape(r, c)


class LevelX(Level):
    def local(s, C, rows, t, restore=False):
        Kc = s.K[np.ix_(C, C)]
        c = 1 / np.sqrt(np.diag(Kc))
        n = len(C)
        w, V = mp.eigsy(tomp(Kc * np.outer(c, c)))
        w, V = told(w, n, 1).ravel(), told(V, n, n)
        keep = w > m2d.KCUT**2 * w.max()
        F = c[:, None] * (V[:, keep] / np.sqrt(w[keep]))
        Q = np.linalg.svd(t.astype(float))[2][len(t):].astype(LD)
        Q = Q - (Q @ t.T) @ t
        info = dict(rk=0, least=1.0, amp=0.0)
        if len(Q) == 0:
            return F, np.zeros((n, len(rows)), LD), info
        A = (Q @ s.G[np.ix_(rows, C)]) @ F
        if A.shape[0] > A.shape[1]:
            raise ValueError('more rows than functions')
        U, sv, Vm = mp.svd_r(tomp(A.T), full_matrices=True)       # A' = U sv Vm  ->  A = Vm' sv U'
        k = A.shape[0]
        sv = told(sv, k, 1).ravel()
        Um, Vr = told(Vm, k, k).T, told(U, A.shape[1], A.shape[1]).T   # A = Um sv Vr[:k]
        rk = int((sv > m2d.RTOL * sv[0]).sum())
        info.update(rk=rk, short=k - rk, least=float(sv[rk - 1] / sv[0]) if rk else 0.0, amp=float(1 / sv[rk - 1]) if rk else 0.0)
        Y = F @ Vr[rk:].T
        T = F @ (Vr[:rk].T / sv[:rk]) @ (Um[:, :rk].T @ Q) if restore else None
        return Y, T, info


class SolverX(m2d.Solver):
    def __init__(s, n, wet):
        ms, K, B, sc, edges = assemble(n, wet, normalise=False)
        K, B = K.astype(LD), B.astype(LD)
        sc = np.sqrt((B * B).sum(1))
        B = B / sc[:, None]
        s.rowscale, s.B, s.K0 = sc, B, K
        l = LevelX(ms, K, B, [[i] for i in range(n * n)], sc**2, edges)
        s.lv, s.P, s.Tt, s.R, s.patch = [l], [], [], [], []
        s.stat = dict(amp=0.0, short=0, least=1.0, pamp=0.0)
        while l.ms.n > 2:
            s.patch.append(s.patches(l))
            l = s.merge(l)
            l.__class__ = LevelX
            s.lv.append(l)
        rows = list(range(l.G.shape[0]))
        t, sets = l.closing(rows)
        s.Y0, s.T0, info = l.local(np.arange(l.ms.nd), rows, t, True)
        s.note(info)
        s.t0, s.sets = s.lv[0].closing(list(range(n * n)))

    def maps(s):
        return m2d.Maps(s, lambda M: np.asarray(M, LD))


def run(mm, F, g, Ud, cyc, limit=60):
    """the loop of run2, keeping every iterate."""
    K, B = mm.K[0], mm.B
    dt = K.dtype
    F, g = F.astype(dt), g.astype(dt)
    U = mm.start(g)
    q = Kq = None
    Us, H = [], []
    fn = np.sqrt((F**2).sum() + (g**2).sum())
    for k in range(limit + 1):
        rr = F - K @ U
        rr = rr - B.T @ mm.pj(mm.treeT(rr))
        gq = mm.pj(g - B @ U)
        Us.append(U)
        H.append(dict(whole=float(np.sqrt((rr**2).sum() + (gq**2).sum()) / fn), rows=float(np.linalg.norm(gq) / np.linalg.norm(g))))
        if H[-1]['whole'] < 1e-13 or k == limit:
            break
        z = cyc(rr)
        Kz = K @ z
        if q is not None:
            for _ in range(2):
                a = Kq @ z
                z, Kz = z - a * q, Kz - a * Kq
        sc = np.sqrt(z @ Kz)
        if not sc > 0:
            break
        q, Kq = z / sc, Kz / sc
        U = U + q * (q @ rr)
    return Us, H


if __name__ == '__main__':
    res = {}
    n = 8
    for e in (0, -1.0, -1.5, -2.0, -2.25, -2.5):
        l = float(10**e)
        wet = run2.sweep_pose(n, l, 'in' if e else 'none')
        rng = np.random.default_rng(1)
        out = {}
        for tag, sv in (('double', m2d.Solver(n, wet)), ('extended', SolverX(n, wet))):
            if tag == 'double':
                K, B = sv.K0, sv.B
                F = K @ rng.standard_normal(len(K))
                g = B @ rng.standard_normal(len(K))
            m = sv.maps()
            fix = lambda r: (lambda z: z - m.tree(m.pj(m.B @ z)))(m.cycle(r))
            Ub, Hb = run(m, F, g, None, m.cycle)
            Uf, Hf = run(m, F, g, None, fix)
            K0 = m.K[0]
            en = lambda v: float(np.sqrt(abs(v @ (K0 @ v))))
            ref = en(Uf[-1])
            k = min(len(Ub), len(Uf))
            st = lambda H: next((i for i, h in enumerate(H) if h['whole'] < 1e-8), None)
            rr = F.astype(K0.dtype) - K0 @ Ub[0]
            rr = rr - m.B.T @ m.pj(m.treeT(rr))
            d1, d2 = m.pj(m.B @ m.cycle(rr)), m.pj(m.B @ m.cycle(rr * 1.3712890625)) / 1.3712890625
            out[tag] = dict(amp=sv.stat['amp'], base_stop=st(Hb), fix_stop=st(Hf), base_rows=Hb[-1]['rows'], fix_rows=Hf[-1]['rows'], base_whole=Hb[-1]['whole'], fix_whole=Hf[-1]['whole'],
                            start=en(Ub[0] - Uf[-1]) / ref, apart=[en(a - b) / ref for a, b in zip(Ub[:k], Uf[:k])],
                            ends_apart=en(Ub[-1] - Uf[-1]) / ref, tree_left=float(np.linalg.norm(m.pj(m.B @ m.tree(g.astype(K0.dtype))) - g) / np.linalg.norm(g)),
                            nonlinear=float(np.linalg.norm(d2 - d1) / np.linalg.norm(d1)), roc0=float(np.linalg.norm(d1) / en(m.cycle(rr))))
            print(e, tag, {a: (b if not isinstance(b, float) else float('%.2g' % b)) for a, b in out[tag].items() if a != 'apart'}, 'apart, largest %.1e' % max(out[tag]['apart']), flush=True)
        res[str(e)] = out
    json.dump(res, open(sys.argv[1], 'w'))
