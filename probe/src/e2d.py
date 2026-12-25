"""python e2d.py MODE OUT [A B]: arms without a rank cut on the 2-D model m2d (copied unchanged), beside the cut.
cut     the model as it is: singular values cut at 1e-10, tree start, in-rows cycle (the control)
count   the same tree and cycle, ranks by counting: Cholesky for the energy, Householder QR for the rows, nothing cut
cutg, countg   those cycles with a global graph map for the start, the multiplier and the put-back of each correction
pg      plain multigrid for K + r B'B (whole patch solves, plain interpolation, no kernel basis, no restoring map in it),
        each correction put back in the rows by the graph map; r = 1e4 (pg2: 1e2, pg6: 1e6, pg0: 0); pgturn: put-back with the sign turned
The graph map: least diagonal-metric field meeting the rows, by one Householder QR, rank by the count of joined sets."""
import json, sys
import numpy as np
import scipy.linalg as sla
import m2d
from m2d import Solver, Level, Mesh, interp, assemble

LOCAL_CUT = Level.local


def complement(t):
    return np.linalg.svd(t)[2][len(t):]


def local_count(s, C, rows, t, restore=False):
    Kc = s.K[np.ix_(C, C)]
    c = 1 / np.sqrt(np.diag(Kc))
    L = np.linalg.cholesky(Kc * np.outer(c, c))
    F = c[:, None] * sla.solve_triangular(L, np.eye(len(C)), lower=True).T
    m = len(rows) - len(t)
    info = dict(rk=0, least=1.0, amp=0.0, short=0)
    if m == 0:
        return F, np.zeros((len(C), len(rows))), info
    assert m <= len(C)
    Q = complement(t)
    Qh, R = np.linalg.qr(((Q @ s.G[np.ix_(rows, C)]) @ F).T, mode='complete')
    R = R[:m]
    d = np.abs(np.diag(R))
    info.update(rk=m, least=float(d.min() / d.max()), amp=float(1 / d.min()))
    Y = F @ Qh[:, m:]
    T = F @ Qh[:, :m] @ sla.solve_triangular(R, Q, trans='T') if restore else None
    return Y, T, info


def graph_map(K, B, t0):
    mi = 1 / np.sqrt(np.diag(K))
    Q = complement(t0)
    m = len(Q)
    Qh, R = np.linalg.qr(((Q @ B) * mi).T, mode='complete')
    R = R[:m]
    d = np.abs(np.diag(R))
    T = (mi[:, None] * Qh[:, :m]) @ sla.solve_triangular(R, Q, trans='T')
    return T, mi[:, None] * Qh[:, m:], float(d.min() / d.max())


class PG:
    def __init__(s, K, B, n, r):
        Kr = K + r * (B.T @ B)
        ms = Mesh(n)
        s.K, s.P, s.patch = [Kr], [], []
        while ms.n > 2:
            pl = []
            for i in range(ms.n - 1):
                for j in range(ms.n - 1):
                    C = ms.inside([(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)])
                    pl.append((C, sla.cho_factor(Kr[np.ix_(C, C)]), Kr[C]))
            s.patch.append(pl)
            E = interp(ms.n // 2)
            Kr = E.T @ Kr @ E
            ms = Mesh(ms.n // 2)
            s.P.append(E), s.K.append(Kr)
        s.last = sla.cho_factor(Kr)

    def cycle(s, b, i=0):
        if i == len(s.K) - 1:
            return sla.cho_solve(s.last, b)
        x = np.zeros_like(b)
        for C, f, KC in s.patch[i]:
            x[C] += sla.cho_solve(f, b[C] - KC @ x)
        x += s.P[i] @ s.cycle(s.P[i].T @ (b - s.K[i] @ x), i + 1)
        for C, f, KC in s.patch[i][::-1]:
            x[C] += sla.cho_solve(f, b[C] - KC @ x)
        return x


def loop(K, B, pj, mult, F, g, U, cyc, Ud, limit=80, stop=1e-10):
    fn = float(np.sqrt((F**2).sum() + (g**2).sum()))
    eU = float(np.sqrt(Ud @ (K @ Ud)))
    aB = np.abs(B)
    q = Kq = None
    H = []
    for k in range(limit + 1):
        rr = F - K @ U
        rr = rr - B.T @ mult(rr)
        gq = pj(g - B @ U)
        e = U - Ud
        H.append(dict(whole=float(np.sqrt((rr**2).sum() + (gq**2).sum())) / fn, rows=float(np.linalg.norm(gq) / np.linalg.norm(g)),
                      rows_scaled=float(np.abs(gq).max() / (aB @ np.abs(U) + np.abs(g)).max()), energy=float(np.sqrt(abs(e @ (K @ e)))) / eU))
        if H[-1]['whole'] < stop or k == limit or not np.isfinite(H[-1]['whole']):
            break
        z = cyc(rr)
        Kz = K @ z
        if q is not None:
            for _ in range(2):
                a = Kq @ z
                z, Kz = z - a * q, Kz - a * Kq
        s = np.sqrt(z @ Kz)
        if not s > 0:
            H[-1]['broke'] = 1
            break
        q, Kq = z / s, Kz / s
        U = U + q * (q @ rr)
    return H


def summary(H):
    st = next((k for k, h in enumerate(H) if h['whole'] < 1e-8), None)
    en = next((k for k, h in enumerate(H) if h['energy'] < 1e-8), None)
    at = H[st] if st is not None else H[-1]
    return dict(steps=st, steps_energy=en, run=len(H) - 1, rows0=H[0]['rows'], rows_stop=at['rows'], rows_worst=max(h['rows'] for h in H),
                rows_scaled_worst=max(h['rows_scaled'] for h in H), energy_end=H[-1]['energy'], whole_end=H[-1]['whole'], start_energy=H[0]['energy'])


def case(n, wet, seed, data='B', arms=('cut', 'count', 'cutg', 'countg', 'pg', 'pg2', 'pg6', 'pg0', 'pgturn')):
    ms, K, B, sc, edges = assemble(n, wet)
    lv = Level(ms, K, B, [[i] for i in range(n * n)], sc**2, edges)
    t0, sets = lv.closing(list(range(n * n)))
    pj = lambda v: v - t0.T @ (t0 @ v)
    rng = np.random.default_rng(seed)
    F = K @ rng.standard_normal(len(K))
    g = B @ rng.standard_normal(len(K)) if data == 'B' else pj(rng.standard_normal(len(B)))
    Tg, Z, gleast = graph_map(K, B, t0)
    Ug = Tg @ g
    Ug = Ug + Tg @ pj(g - B @ Ug)
    Ud = Ug + Z @ np.linalg.solve(Z.T @ K @ Z, Z.T @ (F - K @ Ug))
    out = dict(n=len(K), rows=len(B), sets=len(sets), graph_least=gleast, ref_rows=float(np.linalg.norm(pj(g - B @ Ud)) / np.linalg.norm(g)),
               ref_grad=float(np.linalg.norm(Z.T @ (F - K @ Ud)) / np.linalg.norm(Z.T @ F)), ref_energy=float(Ud @ K @ Ud),
               graph_start_energy=float(np.sqrt(Ug @ K @ Ug / (Ud @ K @ Ud))), arms={})
    multg = lambda rr: pj(Tg.T @ rr)
    back = lambda cy, sg=-1.0: (lambda r: (lambda z: z + sg * (Tg @ pj(B @ z)))(cy(r)))
    for a in arms:
        try:
            if a in ('cut', 'count', 'cutg', 'countg'):
                m2d.Level.local = LOCAL_CUT if a.startswith('cut') else local_count
                sv = Solver(n, wet)
                m = sv.maps()
                if a.endswith('g'):
                    H = loop(K, B, pj, multg, F, g, Ug, back(m.cycle), Ud)
                else:
                    H = loop(K, B, pj, lambda rr: m.pj(m.treeT(rr)), F, g, m.start(g), m.cycle, Ud)
                o = summary(H)
                o.update(short=int(sv.stat['short']), amp=float(sv.stat['amp']), least=float(sv.stat['least']))
            else:
                r = float(a[3:]) if a.startswith('pgr') else dict(pg=1e4, pg2=1e2, pg6=1e6, pg0=0.0, pgturn=1e4)[a]
                H = loop(K, B, pj, multg, F, g, Ug, back(PG(K, B, n, r).cycle, 1.0 if a == 'pgturn' else -1.0), Ud)
                o = summary(H)
        except (np.linalg.LinAlgError, AssertionError, FloatingPointError) as ex:
            o = dict(error=type(ex).__name__ + ': ' + str(ex)[:60])
        finally:
            m2d.Level.local = LOCAL_CUT
        out['arms'][a] = o
    return out


def open_all(n):
    return {(o, i, j): (0.0, 1.0) for i in range(n) for j in range(n) for o, ok in (('v', i < n - 1), ('h', j < n - 1)) if ok}


def birth(n, eps, rho):
    """cell (2, 3) newborn at the vertex (2, 3): a wet part eps to the cell (1, 3) outside its merge, rho * eps to (2, 2) inside it."""
    w = open_all(n)
    w['v', 1, 3], w['h', 2, 2], w['v', 2, 3], w['h', 2, 3] = (0.0, eps), (0.0, rho * eps), (0.0, 0.0), (0.0, 0.0)
    return w


def throat(n, eps, a=0.37):
    """a wall between the columns i = 3 and 4, wet only on a part eps of one face: one joined set through a throat."""
    w = open_all(n)
    for j in range(n):
        w['v', 3, j] = (a, a + eps) if j == 2 else (0.0, 0.0)
    return w


def sliverpose(n, seed):
    """mixed pose: faces open, part open or closed at random, then 1 to 4 faces wet over 10^-12 .. 10^-1 at an end or inside."""
    rng = np.random.default_rng(seed)
    w = {}
    for f in open_all(n):
        u = rng.random()
        a = rng.uniform(0, 0.7)
        w[f] = (0.0, 1.0) if u < 0.6 else (a, min(1.0, a + rng.uniform(0.2, 1))) if u < 0.85 else (0.0, 0.0)
    fs = sorted(w)
    for _ in range(rng.integers(1, 5)):
        l = float(10**rng.uniform(-12, -1))
        k = rng.integers(3)
        a = rng.uniform(0.1, 0.8)
        w[fs[rng.integers(len(fs))]] = (0.0, l) if k == 0 else (1 - l, 1.0) if k == 1 else (a, a + l)
    for i in range(n):                                   # no cell without a wet face (its row would be empty)
        for j in range(n):
            fc = [f for f in (('v', i - 1, j), ('v', i, j), ('h', i, j - 1), ('h', i, j)) if f in w]
            if all(w[f][1] <= w[f][0] for f in fc):
                w[fc[rng.integers(len(fc))]] = (0.0, 1.0)
    return w


def plain(n, seed):
    rng = np.random.default_rng(seed)
    w = {}
    for f in open_all(n):
        u = rng.random()
        a = rng.uniform(0, 0.5)
        w[f] = (0.0, 1.0) if u < 0.7 else (a, min(1.0, a + rng.uniform(0.4, 1)))
    return w


def main(mode, out, a=0, b=0):
    n, recs = 8, []
    add = lambda name, w, seed, **kw: recs.append(dict(case=name, **case(n, w, seed, **kw)))
    if mode == 'one':
        add('open', open_all(n), 1)
        add('birth_1e-6_1', birth(n, 1e-6, 1.0), 1)
    elif mode == 'ordinary':
        add('open', open_all(n), 1)
        for s in range(a, b):
            add('plain_%d' % s, plain(n, 100 + s), 1)
    elif mode == 'birth':
        for rho in (1.0, 0.1, 1e-3):
            for e in range(2, 13):
                for d in ('B', 'R'):
                    add('birth_1e-%d_%g_%s' % (e, rho, d), birth(n, 10.0**-e, rho), 1, data=d)
    elif mode == 'throat':
        for e in range(1, 13):
            for d in ('B', 'R'):
                add('throat_1e-%d_%s' % (e, d), throat(n, 10.0**-e), 1, data=d)
    elif mode == 'sliver':
        for s in range(a, b):
            add('sliver_%d' % s, sliverpose(n, 500 + s), 1)
    elif mode == 'rscan':
        ar = ('cut', 'pgr1', 'pgr10', 'pg2', 'pgr1e3', 'pg')
        for s in range(10):
            add('plain_%d' % s, plain(n, 100 + s), 1, arms=ar)
            add('sliver_%d' % s, sliverpose(n, 500 + s), 1, arms=ar)
        for e in (6, 12):
            add('birth_1e-%d_0.001_R' % e, birth(n, 10.0**-e, 1e-3), 1, data='R', arms=ar)
    json.dump(recs, open(out, 'w'), indent=0)
    for r in recs:
        print(r['case'], 'ref', '%.1e %.1e' % (r['ref_rows'], r['ref_grad']), 'gleast %.1e' % r['graph_least'],
              {k: (v.get('steps'), '%.0e' % v['rows_worst'], '%.0e' % v['energy_end'], v.get('short', '')) if 'error' not in v else v['error'] for k, v in r['arms'].items()}, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
