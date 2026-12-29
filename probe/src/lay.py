"""Points for a sheet of any chain or oblique bend, no fitted mesh: r7gpt's idea with a thin shell.
The body's own box, made wider by D on every side in REST places, is a grid of pieces; the room keeps its lattice. A shell point has share chi = product over the three directions of 1 - step(e/D),
e = how far outside the box in that direction; a room point has 1 - sum of chi over all its rest places. Shares are exact opposites, so nothing is read twice.
D = min(.3 cell, .9 x gap to a wall, .45 x gap to itself, .6 x inner bend radius): the gaps are numbers of the scene."""
import math, numpy as np


def step(e): e = np.clip(e, 0, 1); return e**3 * (10 - 15 * e + 6 * e * e)
def chi(q, h, D): e = np.maximum(np.abs(q) - h, 0) / D; o = np.prod(1 - step(e), -1); return np.where(np.isnan(o), 0., o)
def graded(marks, top, slope, least=1):
    """ends of pieces between marked places {place: size}; sizes grow linearly from every place"""
    L = sorted(marks.items()); out = [L[0][0]]
    for (a, _), (b, _) in zip(L[:-1], L[1:]):
        x = np.linspace(a, b, 2001); s = np.full_like(x, top)
        for p, v in L: s = np.minimum(s, v + slope * np.abs(x - p))
        c = np.r_[0, np.cumsum((1 / s[1:] + 1 / s[:-1]) / 2 * np.diff(x))]; n = max(least, int(np.ceil(c[-1] - .15))); out += np.interp(np.arange(1, n + 1) / n * c[-1], c, x).tolist(); out[-1] = b
    return np.array(out)


def points(S, sh, n, lev=1., h=1., D=None, first=.04, top=.55, slope=.9, room=.5, band=1., shift=0., knots=None):
    """-> groups (points (pieces, q, 3), weights, label), label 1 in the body; and a report"""
    al = S['al']; f = min(first * h, 1.2 / math.sqrt(al) if al else 1.) / lev; H = np.array(S['room']); R = min([1 / abs(k) - sh.h[2] for *_, k in sh.seg if abs(k) > 1e-12] or [9.]); gaps = S.get('gaps', {}); D = D or min(.3 * h, .9 * gaps.get('wall', 9.), .45 * gaps.get('self', 9.), .6 * R); g = []
    for a in range(3):
        m = {-sh.h[a] - D: D / 2 / lev, -sh.h[a]: f, sh.h[a]: f, sh.h[a] + D: D / 2 / lev}
        for l in S['loads'].values():
            for p in l:
                for v in (p['box'][0][a], p['box'][1][a]):
                    if abs(abs(v) - sh.h[a]) > 1e-9: m[round(float(v), 12)] = .15 * h / lev
        if a == 0 and sh.sb == 0:
            for v in sh.seg[1:, 0]:
                if all(abs(v - q) > .02 for q in m): m[round(float(v), 12)] = .3 * h / lev
        if a == 1 and S['mirror']: m = {k: v for k, v in m.items() if k > 0}; m[0.] = .5 * h / lev
        if knots is not None:                      # repair 1: pieces also end at the body's own spline lines (r7gpt's rule names them; left out at first)
            for v in knots[a]:
                if min(m) < v < max(m) and all(abs(v - q) > 1e-6 for q in m): m[round(float(v), 12)] = top * h / lev
        g.append(graded(m, top * h / lev / (2 if sh.seg[:, 6].any() and a == 0 else 1), slope / lev))
    x, w = np.polynomial.legendre.leggauss(n); x = (x + 1) / 2; w = w / 2; lo = np.stack([v.ravel() for v in np.meshgrid(*[q[:-1] for q in g], indexing='ij')], -1); dl = np.stack([v.ravel() for v in np.meshgrid(*[np.diff(q) for q in g], indexing='ij')], -1); X = np.stack([v.ravel() for v in np.meshgrid(x, x, x, indexing='ij')], -1); W = np.einsum('i,j,k->ijk', w, w, w).ravel()
    q = lo[:, None] + dl[:, None] * X; y, det = sh.place(q); wt = W * dl.prod(1)[:, None] * det; mid = lo + dl / 2; body = (np.abs(mid) < sh.h).all(1); assert (det > 0).all(), 'shell folds'; out = [(y[body], wt[body], 1)]; wt = wt * chi(q, sh.h, D); inside = ((y > 0) & (y < H)).all(-1); lost = float(np.where(inside, 0, wt)[~body].sum()); near = [(y[~body], np.where(inside, wt, 0)[~body])]
    # room lattice
    L = [np.unique(np.round(np.r_[np.linspace(0, H[a], int(round(H[a] / h)) + 1), [H[a] / 2] if a == 1 else []], 12)) for a in range(3)]
    if shift: L = [np.unique(np.r_[v, (v[:-1] + shift * np.diff(v))]) for v in L]
    if S['mirror']: L[1] = L[1][L[1] > H[1] / 2 - 1e-9]
    lo = np.stack([v.ravel() for v in np.meshgrid(*[q[:-1] for q in L], indexing='ij')], -1); dl = np.stack([v.ravel() for v in np.meshgrid(*[np.diff(q) for q in L], indexing='ij')], -1); done = []
    C = np.stack([v.ravel() for v in np.meshgrid(*[np.linspace(0, 1, 4)] * 3, indexing='ij')], -1)
    while len(lo):
        big = dl.max(1) > room * h / lev + 1e-9; p = lo[:, None] + dl[:, None] * C; r = np.concatenate([depth(sh, p[i:i + 4000].reshape(-1, 3), D) for i in range(0, len(p), 4000)]).reshape(len(p), -1); cut = r.min(1) - dl.max(1) / 3 < D; full = r.max(1) + dl.max(1) / 3 < 0; big |= cut & ~full & (dl.max(1) > band * D / lev + 1e-9); done.append((lo[~big & ~full], dl[~big & ~full])); lo, dl = lo[big], dl[big]
        if not len(lo): break
        half = dl > .55 * dl.max(1)[:, None]; o = []; d2 = []       # halve the long sides
        for c in np.ndindex(2, 2, 2): c = np.array(c); k = ((c == 0) | half).all(1); o.append(lo[k] + dl[k] / 2 * c * half[k]); d2.append(np.where(half[k], dl[k] / 2, dl[k]))
        lo, dl = np.concatenate(o), np.concatenate(d2)
    lo, dl = (np.concatenate(v) for v in zip(*done)); y = lo[:, None] + dl[:, None] * X; share = np.concatenate([1 - chi(sh.back(y[i:i + 4000].reshape(-1, 3), 1.2 * D), sh.h, D).sum(-1) for i in range(0, len(y), 4000)]).reshape(y.shape[:2]); wt = W * dl.prod(1)[:, None] * share; near.append((y, wt)); o = []; T = sum(len(a) for a, _ in near)
    for y, wt in near:                             # pieces keep only their living points; grouped by count
        live = np.abs(wt) > 1e-13 * W.max() * D**3 * 1e-3; k = live.sum(1)
        for lo_, hi_ in [(0, n**3 // 4), (n**3 // 4, n**3 // 2), (n**3 // 2, n**3 - 1), (n**3 - 1, n**3)]:
            i = np.flatnonzero((k > lo_) & (k <= hi_))
            if len(i): m = k[i].max(); s = np.argsort(~live[i], axis=1, kind='stable')[:, :m]; Y = np.take_along_axis(y[i], s[..., None], 1); V = np.take_along_axis(np.where(live[i], wt[i], 0), s, 1); dead = np.arange(m) >= k[i][:, None]; Y = np.where(dead[..., None], Y[:, :1], Y); o.append((Y, V, 0))
    rep = dict(D=round(D, 4), grid=[len(v) - 1 for v in g], shell=len(near[0][0]), room=len(near[1][0]), lost=lost, low=float(share.min()), water=sum(v.sum() for _, v, _ in o), body=out[0][1].sum()); return o + out, rep


def depth(sh, x, D):
    """largest overhang of a point over the box, smallest over its rest places; far points: 9"""
    q = sh.back(x, 3 * D); e = (np.abs(q) - sh.h).max(-1); return np.nanmin(np.where(np.isnan(e), 9., e), 1)
