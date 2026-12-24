"""Arm Q: graded functions in a piece's own coordinate, same unknown numbers and supports as the line writing.
Everything is a list of factors (value, d/dx, d/dy)."""
import numpy as np
def mul(*f):
    v, a, b = f[0]
    for w, c, d in f[1:]: v, a, b = v * w, a * w + v * c, b * w + v * d
    return v, a, b
def lin(X, x0, a, b, c=0.):
    """c + a (x - x0) + b (y - y0)"""
    o = np.ones(len(X)); return c + a * (X[:, 0] - x0[0]) + b * (X[:, 1] - x0[1]), a * o, b * o
def one(X): o = np.ones(len(X)); return o, 0 * o, 0 * o
class Own:
    """functions of one piece: held factors times a graded set"""
    def __init__(s, p, c, S):
        b = p.bx[c]; E = p.ext[c]; q = slice(p.st[c], p.st[c + 1]); X, W = p.X[q], p.W[q]; s.b = b
        s.f = [bool(S[0].all()), bool(S[2].all()), bool(S[:, 0].all()), bool(S[:, 2].all())]; R = S.copy()
        if s.f[0]: R[0] = False
        if s.f[1]: R[2] = False
        if s.f[2]: R[:, 0] = False
        if s.f[3]: R[:, 2] = False
        V = np.argwhere(R); s.ok = not any(i == 1 or j == 1 for i, j in V); s.l = E[1] - E[0], E[3] - E[2]; s.m = (W @ X) / W.sum(); x, y = ((X - s.m) / s.l).T; s.t = float((W @ (x * y)) / (W @ (x * x))); s.P = None; s.n = np.ones(1)
        if not s.ok: return
        F = s.ev(X)[0]; s.n = 1 / np.sqrt(W @ F ** 2 / W.sum())
        if len(V):
            P = np.eye(F.shape[1]); C = s.ev(np.stack([b[0 + V[:, 0] // 2], b[2 + V[:, 1] // 2]], -1))[0]
            for r in C: v = r @ P; v = v / np.linalg.norm(v); h = v.copy(); h[0] += 1. if v[0] >= 0 else -1.; h /= np.linalg.norm(h); P = (P - 2 * np.outer(P @ h, h))[:, 1:]
            s.P = P
        s.npt = len(V)
    def ev(s, X):
        b, m, l = s.b, s.m, s.l; I = one(X); x = lin(X, m, 1 / l[0], 0.); y = lin(X, m, 0., 1 / l[1]); q = lin(X, m, -s.t / l[0], 1 / l[1]); n = 2 - s.f[0] - s.f[1], 2 - s.f[2] - s.f[3]; h = b[1] - b[0]
        G = {(2, 2): lambda: [I, x, mul(x, x), q, mul(q, x), mul(q, q), mul(x, x, y), mul(x, q, y), mul(x, x, y, y)], (1, 1): lambda: [I, x, q, mul(x, y)], (1, 2): lambda: [I, x, q, mul(q, y), mul(y, y), mul(x, y, y)],
             (2, 1): lambda: [I, x, mul(x, x), q, mul(q, x), mul(x, x, y)], (0, 0): lambda: [I], (1, 0): lambda: [I, x], (0, 1): lambda: [I, y], (2, 0): lambda: [I, x, mul(x, x)], (0, 2): lambda: [I, y, mul(y, y)]}[n]()
        H = [lin(X, (b[0], 0), 1 / h, 0.)] * s.f[0] + [lin(X, (b[1], 0), -1 / h, 0.)] * s.f[1] + [lin(X, (0, b[2]), 0., 1 / h)] * s.f[2] + [lin(X, (0, b[3]), 0., -1 / h)] * s.f[3]
        out = [np.stack(z, -1) * s.n for z in zip(*[mul(g, *H) for g in G])]
        return out if s.P is None else [z @ s.P for z in out]
class Face:
    """three unknowns on a wet lattice face, on one of the pieces that hold them"""
    def __init__(s, kind, a, xi, yi, sgn, h, t, yj=None, e=0., up=0.): s.__dict__.update(kind=kind, a=a, xi=xi, yi=yi, sgn=sgn, h=h, t=t, yj=yj, e=e, up=up)
    def ln(s, X, cx, cy, c=0., y0=None):                                         # c + cx (x - xi) + cy (y - y0) with x across the face, y along it
        o = np.zeros(2); o[1 - s.a] = s.xi; o[s.a] = s.yi if y0 is None else y0; k = np.zeros(2); k[1 - s.a] = cx; k[s.a] = cy; return lin(X, o, k[0], k[1], c)
    def __call__(s, X):
        H = s.ln(X, -s.sgn / s.h, 0., 1.); q = s.ln(X, -s.t, 1.)
        if s.kind == 'H': return H
        if s.kind == 'sH': return mul(q, H)
        if s.kind == 'syH': return mul(q, s.ln(X, 0., 1.), H)
        L = s.ln(X, 0., -1 / (s.yj - s.yi), 1.) if s.yj is not None else None
        if s.kind == 'HLL': return mul(H, L, s.ln(X, 0., 1 / (s.yi - s.up), 1.))        # up: the other tied end
        if s.kind == 'tP': return mul(q, H, L)                                            # yj: the end where it vanishes
        if s.kind == 'HL': return mul(H, L)
        if s.kind == 'sHL': return mul(q, H, L)
        q = s.ln(X, -s.t, s.e, s.yj - s.yi, s.yj); return mul(q, H, s.ln(X, 0., -s.up / s.h, 1., s.yj)) if s.kind == 'beyond' else None
def build(p, EX, sup, hung, real):
    """p.Q[c]: list of (column, Face), p.Own[c]: (columns, Own)"""
    nc = p.nleaf; p.Q = [[] for _ in range(nc)]; p.Own = {}; pos = [{u: q for q, u in enumerate(nd)} for nd in p.ND]; one_ = lambda e: next(iter(e)) if len(e) == 1 else None; p.stat = dict(both=0, half=0, tied=0, nconf=0, own=0, noown=0, skip=0)
    cen, wl, tied = {}, {}, []
    for (c, o, d, sd), X, wt, *_ in p.FC: cen[(c, o, d)] = cen[(o, c, d)] = (float(wt @ X[:, 1 - d] / wt.sum()), float(X[0, d])); wl[(c, o, d)] = wl[(o, c, d)] = float(wt.sum())
    todo, claim, seen = [], {}, set(); S = lambda u: sup[u]
    for c, ex in enumerate(EX):
        for a in (0, 1):
            for q in (0, 2):
                z = [one_(ex[3 * r + q] if a == 0 else ex[3 * q + r]) for r in range(3)]
                if None in z or any(hung[u] for u in z): continue
                if z[1] in seen: continue
                s = sup[z[1]]
                if len(s) != 2: continue
                seen.add(z[1]); s = sorted(s); k = (s[0], s[1], 1 - a)
                if k not in cen or p.lv[s[0]] != p.lv[s[1]]: p.stat['skip'] += 1; continue
                f = [S(z[0]) <= set(s), S(z[2]) <= set(s)]
                if not any(f):
                    p.stat['tied'] += 1
                    if wl[k] < p.hh[c] * (1 - 1e-12): tied.append((c, a, z, s, *cen[k]))
                    continue
                todo.append((c, a, z, s, f, *cen[k]))
                if not all(f): P = z[2] if f[0] else z[0]; claim[P] = claim.get(P, 0) + 1
    def sums(c, a, xi, yi, sgn): q = slice(p.st[c], p.st[c + 1]); x, y = p.X[q][:, 1 - a] - xi, p.X[q][:, a] - yi; return x, y, p.W[q] * (1 - sgn * x / p.hh[c]) ** 2
    p.fz = []
    for c0, a, z, s, f, yi, xi in todo:
        fid = len(p.fz); p.fz.append((z, sorted(set().union(*(sup[u] for u in z)))));         lo, hi = p.bx[c0][2 * a:2 * a + 2]; T = {}; h = p.hh[c0]
        for c in s:
            sgn = 1. if p.bx[c][2 - 2 * a:4 - 2 * a].mean() > xi else -1.; x, y, w = sums(c, a, xi, yi, sgn); t = float((w @ (x * y)) / (w @ (x * x))); T[sgn] = t
            if all(f): p.stat['both'] += 1; p.Q[c] += [(pos[c][u], Face(k, a, xi, yi, sgn, h, t), fid) for u, k in zip(z, ('H', 'sH', 'syH'))]
            else:
                yj, u0, P = (hi, z[0], z[2]) if f[0] else (lo, z[2], z[0]); p.stat['half'] += 1; p.Q[c] += [(pos[c][u], Face(k, a, xi, yi, sgn, h, t, yj), fid) for u, k in zip((u0, z[1]), ('HL', 'sHL'))]
        if all(f): continue
        far = sorted(S(P) - set(s))
        if claim[P] > 1 or hung[P] or any(p.lv[x] != p.lv[c0] or len([1 for e in EX[x] if P in e]) != 1 for x in far): p.stat['nconf'] += 1; continue
        up = 1. if yj == hi else -1.
        for c in s: sgn = 1. if p.bx[c][2 - 2 * a:4 - 2 * a].mean() > xi else -1.; F = Face('syH', a, xi, yi, sgn, h, T[sgn]); p.Q[c].append((pos[c][P], F, fid))
        for c in far:
            sgn = 1. if p.bx[c][2 - 2 * a:4 - 2 * a].mean() > xi else -1.; x, y, w = sums(c, a, xi, yj, sgn); s0 = yj - yi - T[sgn] * x; e = -float((w @ (s0 * y)) / (w @ (y * y))) if len(far) == 1 else 0.
            F = Face('beyond', a, xi, yi, sgn, h, T[sgn], yj, e, up); F.scale = 1.; p.Q[c].append((pos[c][P], (F, yj - yi), fid))
    for c in range(nc):
        o = np.flatnonzero(p.cnt[p.ND[c]] == 1)
        if not len(o): continue
        E = p.EE[c]; S_ = (abs(E[:, o]).max(1) == 0).reshape(3, 3)
        if (~S_).sum() == len(o) == np.linalg.matrix_rank(E[:, o]):
            w = Own(p, c, S_)
            if w.ok and w.ev(p.X[p.st[c]:p.st[c] + 1])[0].shape[1] == len(o): p.Own[c] = (o, w); p.stat['own'] += 1; continue
        p.stat['noown'] += 1
    p.on = np.ones(len(p.fz), bool)
    if p.arm[2:] in 'RT': choose(p)
    if p.arm[2:] == 'T': tiedfaces(p, EX, tied, claim, pos, sums)
def tiedfaces(p, EX, tied, claim, pos, sums):
    """arm T: also the wet faces with both ends tied: H l+ l-, s H l-, s H l+, the last two carried on beyond the lines; faces in the order of the line rule's least eigenvalue, a tied unknown is given once, and only where the graded rule has the larger one"""
    rec = []; taken = set(claim); p.ntied = 0
    def blk(cs, z, col):
        u = list(z) + [int(x) for c in cs for x in p.ND[c] if p.cnt[x] == 1 and x not in z]; ix = {x: j for j, x in enumerate(u)}; K = np.zeros((len(u), len(u)))
        for c in cs:
            q = slice(p.st[c], p.st[c + 1]); X = p.X[q]
            if c not in base: base[c] = full(p, c, X)
            N, a, b = [v.copy() for v in base[c]]
            for j, F in col.get(c, []):
                for v, y in zip((N, a, b), F(X) if isinstance(F, Face) else [F[1] * y for y in F[0](X)]): v[:, j] = y
            w = 1 / (1 + p.lk * p.Ph[q]); dw = -(w * w * p.lk)[:, None] * p.dPh[q]; sq = np.sqrt(p.W[q])[:, None]; k = [(j, ix[int(x)]) for j, x in enumerate(p.ND[c]) if int(x) in ix]; J, I = np.array(k).T
            M = np.concatenate([(a * w[:, None] + N * dw[:, :1]) * sq, (b * w[:, None] + N * dw[:, 1:]) * sq])[:, J]; K[np.ix_(I, I)] += M.T @ M
        d = 1 / np.sqrt(np.diag(K)); return float(np.linalg.eigvalsh(K * d[:, None] * d)[0])
    base = {}
    for c0, a, z, s, yi, xi in tied:
        if z[0] in taken or z[2] in taken or p.hung[z[0]] or p.hung[z[2]]: continue
        cs = sorted(set().union(*(p.sup[u] for u in z)))
        if any(p.lv[c] != p.lv[c0] or any(len([1 for e in EX[c] if u in e]) != 1 for u in z if u in pos[c]) for c in cs): continue
        lo, hi = p.bx[c0][2 * a:2 * a + 2]; h = p.hh[c0]; col = {}; T = {}; sg = lambda c: 1. if p.bx[c][2 - 2 * a:4 - 2 * a].mean() > xi else -1.
        for c in s:
            x, y, w = sums(c, a, xi, yi, sg(c)); t = T[sg(c)] = float((w @ (x * y)) / (w @ (x * x)))
            col[c] = [(pos[c][z[1]], Face('HLL', a, xi, yi, sg(c), h, t, hi, 0., lo)), (pos[c][z[2]], Face('tP', a, xi, yi, sg(c), h, t, lo)), (pos[c][z[0]], Face('tP', a, xi, yi, sg(c), h, t, hi))]
        for P, yj, yo, up in ((z[2], hi, lo, 1.), (z[0], lo, hi, -1.)):
            far = sorted(p.sup[P] - set(s)); v = (yo - yj) / (yo - yi)                          # value of the other line's factor on this line
            for c in far:
                x, y, w = sums(c, a, xi, yj, sg(c)); s0 = yj - yi - T[sg(c)] * x; e = -float((w @ (s0 * y)) / (w @ (y * y))) if len(far) == 1 else 0.
                col.setdefault(c, []).append((pos[c][P], (Face('beyond', a, xi, yi, sg(c), h, T[sg(c)], yj, e, up), v)))
        rec.append((blk(cs, z, {}), z, cs, col))
    for l, z, cs, col in sorted(rec, key=lambda r: r[0]):
        if z[0] in taken or z[2] in taken: continue
        g = blk(cs, z, col)
        if g > l:
            taken |= {z[0], z[2]}; i = len(p.on); p.on = np.r_[p.on, True]; p.ntied += 1; p.lam.append([l, g])
            for c, q in col.items(): p.Q[c] += [(j, F, i) for j, F in q]
    p.stat['tied_on'] = p.ntied; p.stat['tied_cut'] = len(tied)
def choose(p):
    """arm R: for every face the three unknowns are written by the line rule or by the graded rule, whichever has the larger least eigenvalue in the block of the three and the pieces' own functions (scalar energy, unit diagonal)"""
    on = p.on; out = []; k = 1e300; G = [{} for _ in range(2)]
    for v in (0, 1):
        p.on = np.full(len(on), bool(v))
        for c in sorted(set().union(*(set(cs) for _, cs in p.fz))):
            q = slice(p.st[c], p.st[c + 1]); N, a, b = full(p, c, p.X[q]); w = 1 / (1 + p.lk * p.Ph[q]); dw = -(w * w * p.lk)[:, None] * p.dPh[q]; sq = np.sqrt(p.W[q])[:, None]
            G[v][c] = np.concatenate([(a * w[:, None] + N * dw[:, :1]) * sq, (b * w[:, None] + N * dw[:, 1:]) * sq])
    p.on = on; p.lam = []
    for i, (z, cs) in enumerate(p.fz):
        l = []
        for v in (0, 1):
            u = list(z) + [int(x) for c in cs for x in p.ND[c] if p.cnt[x] == 1 and x not in z]; ix = {x: j for j, x in enumerate(u)}; K = np.zeros((len(u), len(u)))
            for c in cs:
                k = [(j, ix[int(x)]) for j, x in enumerate(p.ND[c]) if int(x) in ix]; J, I = np.array(k).T; M = G[v][c][:, J]; K[np.ix_(I, I)] += M.T @ M
            d = 1 / np.sqrt(np.diag(K)); l.append(float(np.linalg.eigvalsh(K * d[:, None] * d)[0]))
        p.on[i] = l[1] > l[0]; p.lam.append(l)
    p.stat['on'] = int(p.on.sum()); p.stat['faces'] = len(on); p.stat['worst_choice'] = min((max(l) for l in p.lam), default=None)
def full(p, c, X, grad=True):
    """all functions of leaf c (columns ND[c]) at X: value, d/dx, d/dy"""
    out = [z @ p.EE[c] for z in p.nine(c, X)]
    if p.arm[2:] in ('Q', 'R', 'O', 'T'):
        for q, F, i in p.Q[c] if p.arm[2:] != 'O' else []:
            if not p.on[i]: continue
            r = F(X) if isinstance(F, Face) else [F[1] * v for v in F[0](X)]
            for z, v in zip(out, r): z[:, q] = v
        if c in p.Own:
            o, w = p.Own[c]
            for z, v in zip(out, w.ev(X)): z[:, o] = v
    return out if grad else out[0]
def tmat(p):
    """control values of every function in the lattice (cell Bernstein) basis, from 9 points of the whole cell; largest disagreement of two leaves at one unknown; the matrix"""
    import scipy.sparse as sp
    from lw import bern
    g = np.array([.1, .5, .9]); B1 = bern(g, 1 - g, 1.)[0]; B = np.kron(B1, B1); iB = np.linalg.inv(B); D = {}; bad = 0.
    for c in range(p.nleaf):
        b = p.bx[c]; X = np.array([(b[0] + p.hh[c] * u, b[2] + p.hh[c] * v) for u in g for v in g]); N = full(p, c, X, False); s = abs(N).max(0); s = np.where(s > 0, s, 1); T = iB @ N; T2 = np.linalg.lstsq(p.EE[c], T, rcond=None)[0]; bad = max(bad, abs((p.EE[c] @ T2 - T) / s).max())
        for i, u in enumerate(p.ND[c]):
            for j, v in enumerate(p.ND[c]): D.setdefault((int(u), int(v)), []).append((T2[i, j], s[j]))
    for z in D.values(): v = np.array(z); bad = max(bad, float((v[:, 0].max() - v[:, 0].min()) / v[:, 1].max()))
    k = np.array(list(D)); v = np.array([z[0][0] for z in D.values()]); return bad, sp.csc_matrix((v, (k[:, 0], k[:, 1])), (p.nn, p.nn))
