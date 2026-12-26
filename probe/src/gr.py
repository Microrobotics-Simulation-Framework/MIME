"""Scalar corrections for the near-gradient copies inside the preconditioner: step counts and work counts."""
import numpy as np, sys, json, time, resource
import nx

CUT = [6e-6]  # rounding guard of the scalar blocks, about the cube root of the machine's unit; a path-only number
def pinv_block(A, Tc, cut=None):
    cut = cut or CUT[0]
    """factor B with B B' = Tc (A'A)^+ Tc'; A = R Tc"""
    sc = np.linalg.norm(Tc, axis=0); sc[sc == 0] = 1
    U, d, V = np.linalg.svd(np.linalg.qr(A / sc, 'r'))
    r = d > cut * max(d[0], 1e-300)
    return Tc @ (V[r].T / sc[:, None] / d[r])

def pinv_sym(Lm, Tc, cut=1e-18):
    sc = np.sqrt(np.maximum(np.diag(Lm), 0)); sc[sc == 0] = 1
    e, V = np.linalg.eigh(Lm / sc / sc[:, None]); r = e > cut * e[-1]
    return Tc @ (V[:, r] / sc[:, None] / np.sqrt(e[r]))

def patches(kq):
    """2 x 2 scalar cells; returns index arrays and, per function, the number of patches holding it"""
    cx = {}
    for i, (c, a, b) in enumerate(kq): cx.setdefault(c, []).append(i)
    PP = [np.array([q for a in (0, 1) for b in (0, 1) for q in cx.get((i + a, j + b), [])])
          for i, j in sorted({(i - a, j - b) for i, j in cx for a in (0, 1) for b in (0, 1)})]
    cnt = np.zeros(len(kq))
    for P in PP: cnt[P] += 1
    return PP, cnt

def snnz(kq):
    """structural size of a level's scalar matrix"""
    cx = {}
    for c, a, b in kq: cx[c] = cx.get(c, 0) + 1
    return sum(v * cx.get((c[0] + a, c[1] + b), 0) for c, v in cx.items() for a in (-1, 0, 1) for b in (-1, 0, 1))

class Ctx:
    def __init__(s, R, Tg, Lg): s.R, s.Tg, s.Lg, s.rt = R, Tg, Lg, {}
    def T(s, l): return s.Tg['lv'][l][0]
    def kq(s, l): return s.Tg['lv'][l][1]
    def RT(s, l):
        if l not in s.rt: s.rt[l] = s.R @ s.T(l)
        return s.rt[l]

def additive(cx, levels, whole=(), wrong=None, phi=True, weight=False):
    """sum over levels of patch solves; wrong: None, 'trace' or 'safe' (2nd-order operator in place of the defect energy)"""
    n = cx.R.shape[1]; C = np.zeros((n, n)); work = 0; ratio = {}
    for l in levels:
        T, kq, RT = cx.T(l), cx.kq(l), cx.RT(l); work += 2 * int(np.count_nonzero(T))
        PP, cnt = patches(kq)
        if l in whole: PP = [np.arange(len(kq))]; cnt[:] = 1
        if wrong:
            Lm = cx.Lg[l]; sig = (RT * RT).sum() / np.trace(Lm); ratio[l] = float(sig)
            if wrong == 'safe':
                F = pinv_sym(Lm, np.eye(len(kq))); G = RT @ F; sig = float(np.linalg.eigvalsh(G.T @ G)[-1])
        for P in PP:
            if not len(P): continue
            Tc = T[:, P] / np.sqrt(cnt[P]) if weight else T[:, P]
            B = pinv_sym(sig * Lm[np.ix_(P, P)], Tc) if wrong else pinv_block(RT[:, P], Tc)
            C += B @ B.T; work += len(P) ** 2
    if phi and cx.Tg['TP'] is not None:
        TP = cx.Tg['TP']; B = pinv_block(cx.R @ TP, TP); C += B @ B.T; work += 2 * int(np.count_nonzero(TP)) + TP.shape[1] ** 2
    return C, work, ratio

def joint(cx, levels, phi=True):
    Ts = [cx.T(l) for l in levels] + ([cx.Tg['TP']] if phi and cx.Tg['TP'] is not None else [])
    T = np.concatenate(Ts, 1); B = pinv_block(cx.R @ T, T); return B @ B.T, 2 * int(np.count_nonzero(T)) + T.shape[1] ** 2

def cycle(cx, levels, phi=True, sweeps=1, film=None):
    """one symmetric cycle over the levels in the joint scalar set: patches one after another on each level, last level whole
    (with the film trades); returns the correction, and the numbers one use touches if transfers are chained through the first level"""
    Ts = [cx.T(l) for l in levels]; off = np.cumsum([0] + [t.shape[1] for t in Ts])
    hasphi = phi and cx.Tg['TP'] is not None
    if hasphi: Ts.append(cx.Tg['TP'])
    T = np.concatenate(Ts, 1); A = cx.R @ T; nq = A.shape[1]; stages = []; work = 2 * int(np.count_nonzero(Ts[0]))
    for i, l in enumerate(levels):
        kq = cx.kq(l); last = i == len(levels) - 1
        PP = [np.arange(len(kq))] if last else patches(kq)[0]
        if film and hasphi and i == 0:   # film trades join the patches of the first level that lie over them
            g, kp = film; h = LV[l][0]; cxs = sorted({c for c, _, _ in kq}); pk = sorted({(i_ - a_, j_ - b_) for i_, j_ in cxs for a_ in (0, 1) for b_ in (0, 1)})
            pos = []
            for tag, (I,), q, _ in kp:
                bi = int(tag[1]); x0, y0, Rr = g.bod[bi]; th = I * 2 * np.pi / nx.nround(g, bi); pos.append((x0 + g.o + Rr * np.cos(th), y0 + g.o + Rr * np.sin(th)))
            pos = np.array(pos); ext = []
            for (pi, pj), P in zip(pk, PP):
                m_ = (abs(pos[:, 0] / h - pi - .5) <= 1.25) & (abs(pos[:, 1] / h - pj - .5) <= 1.25)
                ext.append(np.r_[P, np.nonzero(m_)[0] + off[-1] - off[i]].astype(int))
            PP = ext
        if last and hasphi: PP = [np.r_[PP[0], np.arange(Ts[-1].shape[1]) + off[-1] - off[i]]]
        Z = []
        for P in PP:
            if not len(P): continue
            P = P + off[i]; sc = np.linalg.norm(T[:, P], axis=0); sc[sc == 0] = 1
            U, d, V = np.linalg.svd(np.linalg.qr(A[:, P] / sc, 'r')); r = d > CUT[0] * max(d[0], 1e-300)
            z = V[r].T / sc[:, None] / d[r]; Z.append((P, z, A[:, P] @ z)); work += (1 if last else 2 * sweeps) * len(P) ** 2
        stages.append(Z); work += (1 if last else 2 * sweeps) * snnz(kq)
    # the scalar matrix is never formed as a product: its small values lie under the rounding of A'A; residuals go through A
    X = np.zeros((nq, nq)); Y = np.zeros((A.shape[0], nq))
    def sweep(Z, order):
        for P, z, Az in (Z if order > 0 else Z[::-1]):
            rhs = -(Az.T @ Y); rhs[:, P] += z.T
            X[P] += z @ rhs; Y[:] += Az @ rhs
    for Z in stages[:-1]:
        for _ in range(sweeps): sweep(Z, 1)
    sweep(stages[-1], 1)
    for Z in stages[-2::-1]:
        for _ in range(sweeps): sweep(Z, -1)
    X = (X + X.T) / 2
    return T @ X @ T.T, work

def base_work(keys):
    cells = {}
    for kk in keys:
        if kk[0][0] != 'p': cells[kk[1]] = cells.get(kk[1], 0) + 1
    nnz = sum(v * cells.get((c[0] + a, c[1] + b), 0) for c, v in cells.items() for a in (-1, 0, 1) for b in (-1, 0, 1))
    pat = sum(sum(cells.get((i + a, j + b), 0) for a in (0, 1) for b in (0, 1)) ** 2
              for i, j in {(c[0] - a, c[1] - b) for c in cells for a in (0, 1) for b in (0, 1)})
    return nnz, pat

LV = [(1, 2), (2, 4), (4, 4), (8, 4), (2, 3), (4, 3), (8, 3), (2, 2), (4, 2), (8, 2)]
def smooth_coarse(cx, l):
    """whole solve on the best copies of smooth coarse potentials of level l"""
    T = cx.Tg['TV'][l]; B = pinv_block(cx.R @ T, T); return B @ B.T, 2 * int(np.count_nonzero(T)) + T.shape[1] ** 2

def add(*rs): return sum(r[0] for r in rs), sum(r[1] for r in rs)

def run(kind, n, gap, modes, pt=5, m=8, only=None):
    t = time.time(); g = nx.Geo(kind, n, gap)
    S, R, (K, XX), M, b, one, Tg = nx.build(g, 0, modes, 2, pt, m, 1, LV=LV, WR=(1, 2, 3), VL=(1, 2, 7) if only and any('V' in o for o in only) else ())
    ZY, ZE = nx.truth(K, M, b, one, 0); del K, M
    out = []
    for a in modes:
        U, d, V = nx.basis(R[a]); Y = U @ ((V / d).T @ (XX[a] @ ZY)); keys = list(S[a].ix); Ra = R[a]
        M0, big = nx.precond(Ra, keys, g, '2'); nnz, pat = base_work(keys); cx = Ctx(Ra, Tg[a], Tg['_L'])
        st = {}; wk = {}; sp = {}; rat = {}
        A = {'base': lambda: (None, 0),
             'E0': lambda: joint(cx, [0]),                       # whole solve, cell-size set of degree 2
             'E4': lambda: joint(cx, [1]),                       # whole solve, degree 4 at cell 2
             'E4c4': lambda: joint(cx, [2]),                     # the same at cell 4
             'E4c8': lambda: joint(cx, [3]),                     # at cell 8
             'EJ4': lambda: joint(cx, [1, 2, 3]),                # whole solve on the three levels together
             'ML4': lambda: additive(cx, [1, 2, 3], whole=(3,))[:2],
             'ML3': lambda: additive(cx, [4, 5, 6], whole=(6,))[:2],
             'ML2': lambda: additive(cx, [7, 8, 9], whole=(9,))[:2],
             'ML4w': lambda: additive(cx, [1, 2, 3], whole=(3,), weight=True)[:2],
             'W4': lambda: additive(cx, [1, 2, 3], whole=(3,), wrong='trace'),
             'W4s': lambda: additive(cx, [1, 2, 3], whole=(3,), wrong='safe')[:2],
             'MG4': lambda: cycle(cx, [1, 2, 3]),
             'MG4b': lambda: cycle(cx, [1, 2, 3], sweeps=2),
             'MG3': lambda: cycle(cx, [4, 5, 6]),
             'MG2': lambda: cycle(cx, [7, 8, 9]),
             'MG4f': lambda: cycle(cx, [1, 2, 3], film=(g, cx.Tg['kp'])),   # film trades in the patches of the first level
             'MG2f': lambda: cycle(cx, [7, 8, 9], film=(g, cx.Tg['kp'])),
             'MG24': lambda: cycle(cx, [1, 3]),
             # smooth coarse potentials (degree, cell): V22 = degree 2 at cell 2 (as many as today's glued level), V42 = degree 4 at cell 2, V44 = degree 4 at cell 4
             'V22': lambda: smooth_coarse(cx, 7), 'V42': lambda: smooth_coarse(cx, 1), 'V44': lambda: smooth_coarse(cx, 2),
             'E0+V22': lambda: add(joint(cx, [0]), smooth_coarse(cx, 7)), 'E0+V42': lambda: add(joint(cx, [0]), smooth_coarse(cx, 1)),
             'E0+V44': lambda: add(joint(cx, [0]), smooth_coarse(cx, 2)),
             'MG4+V42': lambda: add(cycle(cx, [1, 2, 3]), smooth_coarse(cx, 1)), 'MG4+V44': lambda: add(cycle(cx, [1, 2, 3]), smooth_coarse(cx, 2)),
             'MG4f+V42': lambda: add(cycle(cx, [1, 2, 3], film=(g, cx.Tg['kp'])), smooth_coarse(cx, 1)),
             'MG4f+V44': lambda: add(cycle(cx, [1, 2, 3], film=(g, cx.Tg['kp'])), smooth_coarse(cx, 2)),                  # two levels: cell 2 in patches, cell 8 whole
             }
        for name, f in A.items():
            if only and name not in only: continue
            r = f(); C, w = r[0], r[1]
            if len(r) > 2: rat = r[2]
            Mi = M0 if C is None else M0 + C
            st[name] = nx.steps(Ra, Mi, Y, U); wk[name] = w
            if n <= 12: sp[name] = nx.spectrum(Ra, Mi)
            print('#', a, name, st[name], round(time.time() - t), flush=True)
        out.append(dict(kind=kind, n=n, gap=gap, set=a, pt=pt, cut=CUT[0], dof=len(keys), rank=len(d), nnzK=nnz, patch=pat, steps=st, work=wk, spec=sp,
                        ratio=rat, nq=[len(v[1]) for v in Tg[a]['lv']], snnz=[snnz(v[1]) for v in Tg[a]['lv']],
                        nnzT=[int(np.count_nonzero(v[0])) for v in Tg[a]['lv']], t=round(time.time() - t, 1),
                        rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)))
    return out

if __name__ == '__main__':
    a = dict(s.split('=') for s in sys.argv[1:]); nx.RB[0] = float(a.get('rb', .16)); CUT[0] = float(a.get('cut', 6e-6)); only = a['only'].split(',') if 'only' in a else None
    for n in [int(v) for v in a['n'].split(',')]:
        for r in run(a['kind'], n, float(a['gap']), a['modes'].split(','), pt=int(a.get('pt', 5)), only=only):
            print(json.dumps(r), flush=True); open(a.get('out', 'out.jsonl'), 'a').write(json.dumps(r) + '\n')
