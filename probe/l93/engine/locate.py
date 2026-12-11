"""locate (ht85, wave 84 HT): R's point locate converges or stops loudly. The Newton with a verdict, the cells' Bernstein boxes,
the verdict codes and the hold's loud stop. Used by hold.rlocate, hold.newton_q2, fold.newton_fold, fold.rlocate_fold and
seam.inside_skin; the exact face test (the arm) is engine.locx.

The verdict. A Newton run from xi0 takes a fixed `it` steps, unclipped. It is converged when its residual |x(xi) - X|inf is at most
C_LOC times the evaluation's own rounding floor at the returned xi, eps(dtype) x max_k (sum_a |N_a(xi)| |X_ak| + |X_k|), in the
run's dtype. A point whose iterate turns non-finite, or whose J is singular, is frozen there and is not converged. Nothing is
clipped and nothing is returned without its verdict.

A point's verdict over its candidate cells: IN (a candidate took it), OUT (every candidate's Newton converged and none took it, or
no cell's box holds it: proven outside by the Bernstein hull, no Newton), OPEN (none took it and at least one did not converge).
The hold raises LocateStop for every held node with no target; no node is held to 0 silently."""
import numpy as np

C_LOC = 32.0      # declared: the converged verdict's multiple of the evaluation's rounding floor (27 terms, rounded up to 2^5)
TIE = 1e-10       # lead84's tie on a cell face, kept: a point with |xi|inf <= 1 + TIE is the cell's (which of two cells owns a face point)
IN, OUT, OPEN = 'in', 'out', 'open'
_T = np.array([[1.0, 0.0, 0.0], [-0.5, 2.0, -0.5], [0.0, 0.0, 1.0]])   # Lagrange nodes (-1, 0, 1) -> Bernstein control points


class LocateStop(RuntimeError):
    """the hold's loud stop: held nodes with no target. rows: one dict a node (node, X, r, verdict, cell, res, why)"""
    def __init__(self, msg, rows):
        super().__init__(msg)
        self.rows = rows


def floor(N, Xs, X):
    """the evaluation's rounding floor at xi: eps(dtype) x max_k (sum_a |N_a| |X_ak| + |X_k|), one value a point"""
    eps = np.finfo(np.result_type(Xs, X)).eps
    return eps * (np.einsum('pn,pnk->pk', np.abs(N), np.abs(Xs)) + np.abs(X)).max(1)


def newton(shape, Xs, X, xi0, it=30):
    """reference coordinates of X (p, 3) in maps Xs (p, n, 3) with hats shape(xi) -> (N, dN): Newton from xi0, unclipped, a fixed
    `it` steps. Returns xi, res, conv (res <= C_LOC floor), nit (the first step count at which the verdict held; it + 1 if never)
    and dead (frozen: non-finite iterate or singular J). The full batch is evaluated every step (a frozen point's step is zero),
    so a live point's arithmetic is lead84's step for step."""
    p = len(X); xi = np.array(xi0, float, copy=True).reshape(p, 3); dead = np.zeros(p, bool); nit = np.full(p, it + 1)
    with np.errstate(all='ignore'):
        for s in range(it):
            N, dN = shape(xi); x = np.einsum('pn,pnk->pk', N, Xs); J = np.einsum('pnd,pnk->pkd', dN, Xs); r = x - X
            fin = np.isfinite(J).all((1, 2)) & np.isfinite(r).all(1); dead |= ~fin
            cv = ~dead & (np.abs(r).max(1) <= C_LOC * floor(N, Xs, X)); nit[cv & (nit > it)] = s
            J[dead] = np.eye(3); r[dead] = 0.0
            try:
                dx = np.linalg.solve(J, r[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:                              # singular J: those points are frozen, the rest solved alone
                dx = np.zeros((p, 3))
                for i in np.nonzero(~dead)[0]:
                    try:
                        dx[i] = np.linalg.solve(J[i], r[i])
                    except np.linalg.LinAlgError:
                        dead[i] = True
            xn = xi - dx; bad = ~np.isfinite(xn).all(1); dead |= bad
            xi = np.where(dead[:, None], xi, xn)
        N, _ = shape(xi); res = np.abs(np.einsum('pn,pnk->pk', N, Xs) - X).max(1)
        fl = floor(N, Xs, X)
    conv = ~dead & np.isfinite(res) & (res <= C_LOC * fl)
    nit[conv & (nit > it)] = it
    return xi, res, conv, nit, dead, fl


def bern27(Xs):
    """the Bernstein control net (p, 27, 3) of Q2 maps given by their 27 Lagrange nodes (p, 27, 3), node a = 9 i + 3 j + k"""
    B = np.asarray(Xs, float).reshape(-1, 3, 3, 3, 3)
    B = np.einsum('ai,pijkc->pajkc', _T, B); B = np.einsum('bj,pajkc->pabkc', _T, B); B = np.einsum('ck,pabkd->pabcd', _T, B)
    return B.reshape(-1, 27, 3)


def pad(lo, hi):
    """a box's inflation: the face tie (TIE in xi, at most 4 TIE x the box's size in x) and the net's rounding (64 eps x |x|)"""
    eps = np.finfo(np.result_type(lo, hi)).eps
    return 4 * TIE * (hi - lo).max(1, keepdims=True) + 64 * eps * np.maximum(np.abs(lo), np.abs(hi)).max(1, keepdims=True)


def in_box(lo, hi, P):
    """(n, m) bool: point n in box m (inclusive)"""
    return ((P[:, None, :] >= lo[None]) & (P[:, None, :] <= hi[None])).all(2)


class Tally:
    """per point over its candidates: tried, open (not converged), the first open cell and its residual, the best residual"""
    def __init__(self, n):
        self.tried = np.zeros(n, int); self.nopen = np.zeros(n, int); self.ocell = -np.ones(n, int); self.ores = np.full(n, np.nan)
        self.bcell = -np.ones(n, int); self.bres = np.full(n, np.inf); self.nit = []; self.nit_take = []; self.ratio = []; self.rescued = {IN: 0, OUT: 0, OPEN: 0, 'out_root': 0}   # out_root: out by a root outside, not by the exclusion

    def add(self, idx, cells, res, conv, nit, fl, take=None):
        self.tried[idx] += 1; op = ~conv
        if take is not None:
            self.nit_take.append(nit[take & (nit >= 0)])
        first = op & (self.ocell[idx] < 0); self.ocell[idx[first]] = cells[first]; self.ores[idx[first]] = res[first]
        self.nopen[idx[op]] += 1
        rr = np.where(np.isfinite(res), res, np.inf); b = rr < self.bres[idx]; self.bcell[idx[b]] = cells[b]; self.bres[idx[b]] = rr[b]
        ok = conv & np.isfinite(res) & np.isfinite(fl) & (nit >= 0)
        self.nit.append(nit[ok]); self.ratio.append(res[ok] / np.maximum(fl[ok], np.finfo(float).tiny))

    def verdict(self, cell):
        return np.where(cell >= 0, IN, np.where(self.nopen > 0, OPEN, OUT))

    def stats(self):
        nit = np.concatenate(self.nit) if self.nit else np.zeros(0, int); ra = np.concatenate(self.ratio) if self.ratio else np.zeros(0)
        return dict(pairs=int(self.tried.sum()), pairs_conv=int(len(nit)), nit_med=float(np.median(nit)) if len(nit) else None,
                    nit_max=int(nit.max()) if len(nit) else None, res_floor_max=float(ra.max()) if len(ra) else None,
                    cand_med=float(np.median(self.tried)) if len(self.tried) else None, cand_max=int(self.tried.max()) if len(self.tried) else None,
                    **_take_stats(self.nit_take))


def _take_stats(nl):
    """steps of the pairs that took their point (the rest converged outside their cell or were rescued)"""
    t = np.concatenate(nl) if nl else np.zeros(0, int)
    return dict(nit_take_med=float(np.median(t)) if len(t) else None, nit_take_max=int(t.max()) if len(t) else None)


D_EX = 6          # declared: the exclusion's depth (sub-boxes 1/64 of the cell a side) before Newton restarts from what is left
N_RESTART = 16    # declared: the most restarts tried a pair (nearest first); none converging leaves the pair open (loud), never skipped


def _half3(b, ax):
    b0, b1, b2 = (np.take(b, i, axis=ax) for i in range(3)); m_ = (b0 + 2 * b1 + b2) / 4
    return np.stack([b0, (b0 + b1) / 2, m_], ax), np.stack([m_, (b1 + b2) / 2, b2], ax)


def exclude(net, P, extra=None, depth=D_EX):
    """the Bernstein exclusion (exact, no Newton): split the cell's net (3, 3, 3, 3) into eighths while a sub-net's box (inflated
    as pad) holds P. extra(dom) -> (lo, hi): an added range on a sub-box (the fold's zeta (T - Q)). Returns (excluded, the
    surviving sub-boxes' centres in xi, nearest first by their net's centre)"""
    live = [(net, np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]))]
    for d in range(depth + 1):
        nxt = []
        for nt, dom in live:
            lo = nt.min((0, 1, 2)); hi = nt.max((0, 1, 2))
            if extra is not None:
                elo, ehi = extra(dom); lo = lo + elo; hi = hi + ehi
            p = pad(lo[None], hi[None])[0]
            if not ((P >= lo - p) & (P <= hi + p)).all():
                continue
            if d == depth:
                nxt.append((nt, dom)); continue
            for a, na in enumerate(_half3(nt, 0)):
                for b, nb in enumerate(_half3(na, 1)):
                    for c, nc in enumerate(_half3(nb, 2)):
                        h = [(dom[0], (dom[0] + dom[1]) / 2), ((dom[0] + dom[1]) / 2, dom[1])][a] + [(dom[2], (dom[2] + dom[3]) / 2), ((dom[2] + dom[3]) / 2, dom[3])][b] \
                            + [(dom[4], (dom[4] + dom[5]) / 2), ((dom[4] + dom[5]) / 2, dom[5])][c]
                        nxt.append((nc, np.array(h)))
        live = nxt
        if not live:
            return True, np.zeros((0, 3))
    cen = np.array([[(d_[0] + d_[1]) / 2, (d_[2] + d_[3]) / 2, (d_[4] + d_[5]) / 2] for _, d_ in live])
    dist = np.array([np.abs(nt[1, 1, 1] - P).max() for nt, _ in live])
    return False, cen[np.argsort(dist, kind='stable')]


def rescue(shape, Xs, P, net, take, extra=None, it=30):
    """a pair whose Newton from its own start did not converge: the exclusion first (excluded: out, exact); else Newton restarts
    from the surviving sub-boxes' centres, nearest first, at most N_RESTART. take(xi) -> bool: the candidate's own rule.
    Returns (state, xi, res, nit, floor): state IN (a restart converged and take), OUT (excluded, or a restart converged outside)
    or OPEN (no restart converged)"""
    ex, cen = exclude(net, P, extra)
    if ex:
        return OUT, None, np.nan, -1, np.nan
    seen = None
    for x0 in cen[:N_RESTART]:
        xi, res, cv, nit, dead, fl = newton(shape, Xs[None], P[None], x0[None], it)
        if cv[0]:
            if take(xi[0]):
                return IN, xi[0], res[0], int(nit[0]), fl[0]
            seen = seen or (res[0], int(nit[0]), fl[0])
    return (OUT, None) + seen if seen else (OPEN, None, np.nan, -1, np.nan)
