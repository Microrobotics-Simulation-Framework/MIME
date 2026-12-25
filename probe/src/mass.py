"""mass.py: the mass of one step and the read of the old field. The old field is one function on the whole box: the old fluid's closed form where fluid was, the solid's own velocity where solid was; never continued.
Every line is cut by the new surface, the old surface and the outer wall; the same points carry the step's mass, its load and the energy read. Cells: the common refinement of the new and the old lattice."""
import numpy as np
from numba import njit, prange, get_num_threads, get_thread_id
from core import gauss
from fd import phis
from bx import scal
from shape import boxq, lineaxis, segdist, ctr
from mot import vel

def three(C): return C if C.shape[0] > 2 else np.vstack([C, C[:1]])

@njit(cache=False)
def lift(x, C, R, lk, V, e1, e2, vq):
    p1, d1, p2, d2 = phis(x, C, R, 0, e1, e2); ph = p1 + p2; vel(x, ctr(C), V, vq); return p1 / ph, 1 / (1 + lk * ph)

@njit(parallel=True, cache=False)
def moments(x0s, hs, new, old, C, Co, R, lk, lko, V, gx, gw, an, ao, co, nl, own_, e_, a_, l_, z_, deg_, N_, owno, eo, ao_, lo, zo, dego, No, Rm, fo, fm, sums):
    """new, old: leaf of the new and old lattice a subcell belongs to (-1: none). an, ao: places and sizes of those leaves (x, h). co: nl_old x 27 x 3 x m, the lattice part of m old fields; their solid's speeds are the unit motions for m < 6 and zero beyond.
    Rm (leaf, 27, 27): root of the new functions' mass; fo (leaf, 27, 3, m): new functions against old fields; fm (leaf, 27, 3, 6): against the new lift.
    sums: 0 lift.lift, 1 lift.old, 2 old.old (each over fluid and solid, a subcell apart); last: counts"""
    nt = get_num_threads(); m = co.shape[3]; A0 = np.empty((3, 3)); A1 = np.empty((3, 3)); RR = np.array([R[0], R[0], R[1]]); A0[0] = C[0]; A1[0] = C[2]; A0[1] = Co[0]; A1[1] = Co[2]; A0[2] = C[1]; A1[2] = C[1]
    BP = np.empty((nt, 400000, 3)); BW = np.empty((nt, 400000)); BI = np.empty((nt, 400000), np.int64); n = len(new)
    # subcells of one leaf are neighbours in the list: parallel over groups
    st = np.zeros(n + 1, np.int64); ng = 0
    for i in range(n):
        if i == 0 or new[i] < 0 or new[i] != new[i - 1]: st[ng] = i; ng += 1
    st[ng] = n
    for g in prange(ng):
        th = get_thread_id(); P, W, I = BP[th], BW[th], BI[th]; S = np.empty(27); G = np.empty((27, 3)); So = np.empty(27); e1 = np.empty(3); e2 = np.empty(3); vq = np.empty((6, 3)); vo = np.empty((6, 3)); uo = np.empty((3, m)); un = np.empty((3, 6)); Rc = np.zeros((27, 27))
        for i in range(st[g], st[g + 1]):
            c, j, h = new[i], old[i], hs[i]; q = boxq(x0s[i], h, A0, A1, RR, lineaxis(x0s[i], h, A0, A1, RR), gx, gw, P, W, I)
            if q < 0: sums[i, 3, 0, 0] = -1; continue
            k = 0
            for t in range(q):
                if I[t] & 4 and not I[t] & 1: k += 1
            X = np.zeros((k + 27, 27)); X[:27] = Rc; k = 27; so = sums[i]
            for t in range(q):
                if not I[t] & 4: continue
                x = P[t]; w = W[t]; solid = I[t] & 1; was = I[t] & 2 or j < 0
                if not I[t] & 2 and j < 0: so[3, 1, 1] += w
                if was:
                    vel(x, ctr(Co), V, vo)
                    for d in range(3):
                        for r in range(m): uo[d, r] = vo[r, d] if r < 6 else 0.
                else:
                    g_, wh = lift(x, Co, R, lko, V, e1, e2, vo); scal(x, ao[j, :3], ao[j, 3], owno[j], eo[j], ao_[j], lo[j], zo[j], dego[j], No[j], So, G)
                    for d in range(3):
                        for r in range(m):
                            z = 0.
                            for b in range(27): z += So[b] * co[j, b, d, r]
                            uo[d, r] = wh * z + (g_ * vo[r, d] if r < 6 else 0.)
                if solid:
                    vel(x, ctr(C), V, vq); wh = 0.
                    for d in range(3):
                        for r in range(6): un[d, r] = vq[r, d]
                else:
                    if c < 0: so[3, 1, 2] += w; continue
                    g_, wh = lift(x, C, R, lk, V, e1, e2, vq); scal(x, an[c, :3], an[c, 3], own_[c], e_[c], a_[c], l_[c], z_[c], deg_[c], N_[c], S, G)
                    for b in range(27):
                        s = S[b] * wh; X[k, b] = np.sqrt(w) * s
                        for d in range(3):
                            for r in range(m): fo[c, b, d, r] += w * s * uo[d, r]
                            for r in range(6): fm[c, b, d, r] += w * s * g_ * vq[r, d]
                    k += 1
                    for d in range(3):
                        for r in range(6): un[d, r] = g_ * vq[r, d]
                for d in range(3):
                    for r in range(6):
                        for s_ in range(6): so[0, r, s_] += w * un[d, r] * un[d, s_]
                        for s_ in range(m): so[1, r, s_] += w * un[d, r] * uo[d, s_]
                    for r in range(m):
                        for s_ in range(m): so[2, r, s_] += w * uo[d, r] * uo[d, s_]
            if c >= 0 and k > 27: Rc = np.linalg.qr(X)[1]
        if new[st[g]] >= 0: Rm[new[st[g]]] = Rc

def cover(S, So):
    """subcells: every cell of the new lattice's partition, cut further where the old one is finer"""
    look = {(k,) + tuple(map(int, x)): i for i, (k, x) in enumerate(S.leaf)}; loo = {(k,) + tuple(map(int, x)): i for i, (k, x) in enumerate(So.leaf)}
    ref = lambda T, k, x: k < T.L and all(T.o[k + 1][d] <= 2 * x[d] < T.o[k + 1][d] + T.n[k + 1] for d in range(3))
    out = []
    def leaf_old(k, x):
        for q in range(k, -1, -1):
            y = tuple(v >> k - q for v in x)
            if q == k or not ref(So, q, y):
                j = loo.get((q,) + y)
                if j is not None: return j
        return -1
    def down(k, x, c):
        if ref(So, k, x) and all(ref(So, q, tuple(v >> k - q for v in x)) for q in range(k)):
            for b in range(8): down(k + 1, (2 * x[0] + (b >> 2), 2 * x[1] + (b >> 1 & 1), 2 * x[2] + (b & 1)), c)
        else: out.append((c, leaf_old(k, x), k) + x)
    for k in range(S.L + 1):
        I = (np.argwhere(np.ones((S.n[k],) * 3, bool)) + S.o[k]); h = S.h0 / 2**k; lo = S.org + h * I; near = np.maximum(0, np.maximum(lo - S.C[1], S.C[1] - lo - h)); I = I[np.linalg.norm(near, axis=1) < S.R[1]]
        for x in I:
            x = tuple(map(int, x))
            if not ref(S, k, x): down(k, x, look.get((k,) + x, -1))
    a = np.array(out, np.int64); return a[np.argsort(a[:, 0], kind='stable')]

def place(S): X = np.array([x for k, x in S.leaf], float); h = S.h0 / 2.**np.array([k for k, x in S.leaf]); return np.column_stack([S.org + h[:, None] * X, h])

class Step:
    """hook for the leaf assembly. old: dict(S, arg, c (leaf, 27, 3, m)) of the step before, or None (same place, old field zero)"""
    def __init__(s, beta, old=None, ng=4): s.beta, s.old, s.ng = beta, old, ng
    def __call__(s, Lf, Re):
        S = Lf.S; a = Lf.arg; o = s.old or dict(S=S, arg=a, c=np.zeros((len(S.leaf), 27, 3, 7))); s.list = c = cover(S, o['S']); h = S.h0 / 2.**c[:, 2]; nl = len(S.leaf); b = o['arg']; V = np.eye(6); V[3:] /= S.R[0]; gx, gw = gauss(s.ng); m = o['c'].shape[3]
        s.Rm = np.zeros((nl, 27, 27)); s.fo = np.zeros((nl, 27, 3, m)); s.fm = np.zeros((nl, 27, 3, 6)); t = np.zeros((len(c), 4, max(m, 6), max(m, 6))); C, Co = three(S.C), three(o['S'].C)
        moments(S.org + h[:, None] * c[:, 3:], h, c[:, 0].copy(), c[:, 1].copy(), C, Co, S.R, float(S.lk[0]), float(o['S'].lk[0]), V, gx, gw, place(S), place(o['S']), o['c'], nl, *a[12:19], *b[12:19], s.Rm, s.fo, s.fm, t)
        assert t[:, 3, 0, 0].min() >= 0, 'too many points'; q = t.sum(0); s.LL, s.LO, s.OO, s.lost = q[0][:6, :6], q[1][:6, :m], q[2][:m, :m], [float(q[3][1, 1]), float(q[3][1, 2])]
        if not s.beta: return Re
        M = np.zeros((nl, 162, 81)); M[:, :81] = Re; r = np.sqrt(s.beta) * s.Rm
        for d in range(3): M[:, 81 + 27 * d:108 + 27 * d, d::3] = r
        return np.linalg.qr(M, mode='r')
