"""c1.py OUT CASE [CASE ...]: the first code on the scenes of rigs.py. The solver's files run unchanged (run3.py through runpy)."""
import sys, json, time, runpy, resource, os, numpy as np
import light, fd, poses, sysb, mg, twist, mot, direct
from core import gauss
import rigs
if 0:
    import run3                                                      # sent with the rest; run by runpy


class Rig1:
    """light.Light with boxes of any shape a level."""
    def __init__(s, g, d, r=100., ng=4):
        s.r, s.L, s.h0, s.org = r, g['L'], g['h'], np.array(g['org'], float)
        s.o, s.n = [np.array(o, np.int64) for o, _ in g['boxes']], [np.array(n, np.int64) for _, n in g['boxes']]
        t = g['tube']
        s.C = np.array([g['c'], [0., t[0], t[1]] if t else [0., 0., 0.]])
        s.R = np.concatenate([[g['a'], t[2] if t else 0.], g['lo'], g['hi']]).astype(float)
        s.lk = np.full(s.L + 1, s.h0)
        s.sh = [tuple(int(x) for x in 2 * n + 3) for n in s.n]
        s.sz = np.cumsum([0] + [3 * int(np.prod(x)) for x in s.sh])
        gx, gw = gauss(ng); fx, fw = gauss(4)
        s.leaf, s.nleaf, s.e0, ge, ce, pv = [], [], 0., [], [], []
        for K in range(s.L + 1):
            h = s.h0 / 2**K
            I = np.argwhere(np.ones(tuple(s.n[K]), bool)) + s.o[K]
            lo = s.org + h * I
            far = np.maximum(abs(lo - s.C[0]), abs(lo + h - s.C[0]))
            I = I[np.linalg.norm(far, axis=1) > g['a']]
            if K < s.L:
                p = 2 * I
                I = I[~((p >= s.o[K + 1]) & (p < s.o[K + 1] + s.n[K + 1])).all(1)]
            cnt = 0
            for J in np.array_split(I, max(1, len(I) // 300)):
                nc = len(J)
                if nc == 0:
                    continue
                o = [np.empty((nc, 81, 81)), np.empty((nc, 4, 81)), np.empty((nc, 81)), np.empty((nc, 4)), np.empty((nc, 4)), np.empty(nc), np.empty(nc, np.int64), np.empty((nc, 3))]
                fd.asm(J.astype(np.int64), 0, h, s.org, s.C, s.R, d.copy(), s.lk[:1], gx, gw, fx, fw, np.ones((nc, 1, 27)), 0, *o)
                v = o[6] > 0
                cnt += int(v.sum())
                s.leaf += [(K, tuple(x)) for x in J[v]]
                ge.append(o[3][v].ravel()); ce.append(o[4][v].ravel()); pv.append(o[7][v]); s.e0 += o[5][v].sum()
            s.nleaf.append(cnt)
        s.piv = np.concatenate(pv)
        s.nrow = 4 * len(s.leaf)
        s.one = np.concatenate(ce); s.one /= np.linalg.norm(s.one)
        s.ge = s.proj(np.concatenate(ge)); s.e0 = float(s.e0)
        s.tie, s.chain = g['tie'], g['chain']
        s.wet = [set() for _ in range(s.L + 1)]
        for K, x in s.leaf:
            s.wet[K].add(tuple(int(q) for q in x))

    def proj(s, p):
        return p - s.one * (s.one @ p)


def one(case, tag, steps=60):
    t0 = time.time()
    g0 = rigs.scene(**rigs.parse(case))
    d = np.array([0., 0., 1.])
    light.build = lambda pose, L, m, r, h, ecc: (Rig1(g0, d), None, d)
    sys.argv = ['run3.py', '0', str(g0['L']), '--h', repr(g0['h']), '--m', '3', '--ecc', '3.9', '--ref', '1', '--do', 'none', '--out', tag]
    g = runpy.run_path('run3.py', run_name='__main__')
    S, Lf, M, F, G, B = (g[k] for k in ('S', 'Lf', 'M', 'F', 'G', 'B'))
    nr, h, last = np.linalg.norm, [], {}
    nG = nr(G, axis=0)

    def cb(k, U, p):
        w = float(np.max(g['true'](U, p, F, G)))
        h.append([k, w, float(np.max(g['scaled'](U, p, F, G))), float((nr(g['pj'](B @ U) - G, axis=0) / nG).max())])
        if w <= min(x[1] for x in h):
            last['U'] = U.copy()
        return w < 1e-11
    res = dict(case=case, code=1, n=int(Lf.n), leaves=len(S.leaf), by_level=S.nleaf, laid=g0['laid'], volume=float(Lf.vol.sum()), piece_min=float((S.piv[:, 0] / (S.h0 / 2.**Lf.lv)**3).min()))
    try:
        g['bcg'](F, g['start'](G), steps, 0., True, cb)
    except BaseException as e:
        res['fail'] = [type(e).__name__, str(e)[:160]]
    E = g['E'](last['U']); E = (E + E.T) / 2
    f = min(x[1] for x in h)
    res.update(steps=next((x[0] for x in h if x[1] < 1e-8), None), steps_scaled=next((x[0] for x in h if x[2] < 1e-8), None), floor=f, rows_left=h[-1][3], hist=[x[1] for x in h], D=E.tolist(), load_check=g['res']['load_check'])
    if f > 1e-8 and res['n'] < 30000:                    # a direct solve needs over 16 GiB beyond that
        try:
            (U, p), info = direct.lu(S, refill(Lf, M), F, G)
            E = g['E'](U); E = (E + E.T) / 2
            res.update(D_loop=res['D'], D=E.tolist(), direct=info)
        except BaseException as e:
            res['direct_fail'] = [type(e).__name__, str(e)[:160]]
    res['stored'] = np.asarray(M.stored(), float).ravel().tolist() if not isinstance(M.stored(), dict) else {k: float(v) for k, v in M.stored().items()}
    res.update(seconds=time.time() - t0, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    return res


def refill(Lf, M):
    """run3 frees Lf.D: put it back (level 0's root, columns and rows in the leaf order, with the weighted rows)"""
    import scipy.sparse as sp
    D = M.lev[0].D.tocsc()
    inv = np.empty_like(M.perm); inv[M.perm] = np.arange(len(M.perm))
    Lf.D = sp.vstack([D[:, inv], np.sqrt(Lf.r) * Lf.B]).tocsc(); Lf.Dt = Lf.D.T
    return Lf


if __name__ == '__main__':
    out, R = sys.argv[1], []
    cases = sys.argv[2:]
    for c in cases:
        try:
            r = one(c, out + '.tmp')
        except BaseException as e:
            import traceback
            r = dict(case=c, code=1, fail=[type(e).__name__, str(e)[:200], traceback.format_exc()[-600:]])
        R.append(r); json.dump(R, open(out, 'w'))
        print(c, {k: r.get(k) for k in ('n', 'leaves', 'laid', 'steps', 'floor', 'seconds', 'peak', 'fail')}, r['D'][2][2] if 'D' in r else None, flush=True)
    if os.path.exists(out + '.tmp'):
        os.remove(out + '.tmp')
