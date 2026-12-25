"""d3.py ID [--cause] [--fast] [--m M] [--h H] [--dL N] [--tag T] [--open G]: one pose of poses.json, one record out/ID[__tag].json.
Arms: base = the solver as it is; gcg = start and read by the graph map, each correction of the cycle put back in the rows, z <- z - T(B z), before it is made conjugate.
--cause: when base does not stop, or stops with rows unmet, the cause arms run too. --slowcause: the cause arms whatever base does.
--fast: gcg only, no direct solve (finer lattices). Matrix, cycle and loop are the unchanged ones."""
import argparse, json, os, resource, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('id')
ap.add_argument('--cause', action='store_true')
ap.add_argument('--slowcause', action='store_true')
ap.add_argument('--only', default='', help='cause arms to run, by comma; base and gcg are then not run')
ap.add_argument('--fast', action='store_true')
ap.add_argument('--gonly', action='store_true')
ap.add_argument('--h', type=float, default=1.0)
ap.add_argument('--m', type=float, default=3.0)
ap.add_argument('--dL', type=int, default=0)
ap.add_argument('--L', type=int)
ap.add_argument('--body', default='')
ap.add_argument('--tag', default='')
ap.add_argument('--limit', type=int, default=60)
a = ap.parse_args()
import d2, disc
from d3geo import bodies
from geom import Rig, Ellipsoid
from graph import Graph, Failed
from loop import Sys, direct
nr = np.linalg.norm


class Wide(Rig):
    """nested cubes of given half widths, one a level"""

    def __init__(self, bodies, cavity, mid, hw):
        super().__init__(bodies, cavity, mid, 1.0, 0, 1.0)
        self.L = len(hw)
        for k, w in enumerate(hw, 1):
            hp = self.h / 2**(k - 1)
            lo = np.floor((np.asarray(mid) - w - self.org) / hp).astype(int)
            hi = np.ceil((np.asarray(mid) + w - self.org) / hp).astype(int)
            n = min(int((hi - lo).max()), self.n[k - 1])
            lo = np.clip(lo, self.o[k - 1], self.o[k - 1] + self.n[k - 1] - n)
            self.o.append(2 * lo)
            self.n.append(2 * n)


def census(r, leaves, n=12):
    """per piece: is there wall inside with fluid of the same piece on both sides (thin wall), or two different surfaces with fluid between (thin film);
    principal extents of the wet part (root of 12 x the eigenvalues of its second moments, over the cell)."""
    t = (np.arange(n) + 0.5) / n
    T = np.stack(np.meshgrid(t, t, t, indexing='ij'), -1).reshape(-1, 3)
    wall, film, ext = [], [], []
    for i, lf in enumerate(leaves):
        if not lf.touch:
            continue
        s = lf.vol / lf.h**3
        P, W = lf.q
        x = (P - lf.x0) / lf.h
        y = x - (W[:, None] * x).sum(0) / W.sum()
        e = np.sqrt(np.maximum(12 * np.linalg.eigvalsh((W[:, None] * y).T @ y / W.sum()), 0))
        ext.append([lf.k, s] + e.tolist())
        X = lf.x0 + lf.h * T
        own = np.full(len(X), -1)                                  # -1 wet, else the owner; the cavity is nb
        own[r.cavity.dist(X)[0] >= 0] = r.nb
        for j, p in enumerate(r.parts):
            own[p.dist(X)[0] <= 0] = r.owner[j]
        G = own.reshape(n, n, n)
        for d in range(3):
            L = np.moveaxis(G, d, 2).reshape(-1, n)
            aw = af = 0
            tw = tf = n
            for q in L:
                c = np.nonzero(np.diff(q))[0] + 1
                if len(c) < 2:
                    continue
                v = q[np.concatenate([[0], c])]
                ln = np.diff(c)
                for z in range(1, len(v) - 1):
                    if v[z] >= 0 and v[z - 1] == -1 and v[z + 1] == -1:
                        aw += 1
                        tw = min(tw, ln[z - 1])
                    if v[z] == -1 and v[z - 1] >= 0 and v[z + 1] >= 0 and v[z - 1] != v[z + 1]:
                        af += 1
                        tf = min(tf, ln[z - 1])
            if aw:
                wall.append([lf.k, aw / n**2, tw / n])
            if af:
                film.append([lf.k, af / n**2, tf / n])
    w, f, e = (np.array(q).reshape(-1, m) for q, m in ((wall, 3), (film, 3), (ext, 5)))
    kind = np.where((e[:, 3] > .5) & (e[:, 4] > .5), 0, np.where(e[:, 4] > .5, 1, 2))
    area = lambda q: float((q[:, 1] * 4.0**-q[:, 0]).sum()) * r.h**2
    o = dict(wall=dict(number=len(w), area=area(w), thinnest=float(w[:, 2].min()) if len(w) else None, by_level=[int((w[:, 0] == k).sum()) for k in range(r.L + 1)]),
             film=dict(number=len(f), area=area(f), by_level=[int((f[:, 0] == k).sum()) for k in range(r.L + 1)], area_by_level=[area(f[f[:, 0] == k]) for k in range(r.L + 1)]))
    for j, nm in enumerate(('layer', 'strip', 'corner')):
        q = e[kind == j]
        o[nm] = dict(number=len(q), thinnest=float(q[:, 2].min()) if len(q) else None, least_share=float(q[:, 1].min()) if len(q) else None)
    o['two_surfaces'] = int(sum(len(set([r.nb if t == len(r.parts) else int(r.owner[t]) for t in l.touch])) > 1 for l in leaves))
    return o


def loop(S, F, G, limit, Er=None, Ed=None, nD=1.0, start=None, read=None, pj=None, back=None, stop=1e-10, more=4):
    """the block loop of the solver, line for line, with the drag read at every step; ends 4 steps after the stop, at 1e-10 or at the limit"""
    sv = S.sv
    start, read, pj = start or sv.start, read or sv.treeT, pj or S.pj
    S.norms(F, G)
    U = start(G)
    Q = DQ = None
    H, why, hit, US = [], 'limit', None, None
    for k in range(limit + 1):
        DU = S.l.Dx(U)
        KU = S.l.Dty(DU)
        rr = F - KU
        p = pj(read(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        if not np.isfinite(w) or w > 1e60:
            why = 'broke'
            break
        H.append([w, sc, rows, float(nr(Er(U, DU) - Ed) / nD) if Ed is not None else None])
        if w < 1e-8 and hit is None:
            hit, why, US = k, 'stopped', U
        if w < stop or k == limit or (hit is not None and k >= hit + more):
            break
        Z = sv.cycle(rr)
        if back is not None:
            Z = Z - back(pj(S.B @ Z))
        DZ = S.l.Dx(Z)
        if Q is not None:
            for _ in range(2):
                q = DQ.T @ DZ
                Z = Z - Q @ q
                DZ = DZ - DQ @ q
        s = nr(DZ, axis=0)
        try:
            q, r = np.linalg.qr(DZ / s)
            Q = np.linalg.solve(r.T, (Z / s).T).T
        except (np.linalg.LinAlgError, ValueError):
            why = 'broke' if hit is None else why
            break
        DQ = q
        U = U + Q @ (Q.T @ rr)
    if not H:
        return dict(steps=None, reason='broke', history=[]), U
    ks = next((k for k, h in enumerate(H) if h[1] < 1e-8), None)
    e = H[hit] if hit is not None else H[-1]
    R = dict(steps=hit, reason=why, steps10=next((k for k, h in enumerate(H) if h[0] < 1e-10), None), steps_scaled=ks, rows_start=H[0][2], rows1=H[min(1, len(H) - 1)][2], rows_stop=e[2], rows_worst=max(h[2] for h in H), floor=min(h[0] for h in H),
             run=len(H) - 1, drag_error=e[3], drag_error_scaled=H[ks][3] if ks is not None else None, history=[[float('%.3g' % x) if x is not None else None for x in h] for h in H])
    return R, (US if US is not None else U)


def main():
    t0 = time.time()
    c = json.load(open('poses_x.json' if '_' in a.id else 'poses.json'))[a.id]
    L = (a.L if a.L else c['L']) + a.dL
    r = Rig(bodies(c), Ellipsoid(c['cavity']['c'], c['cavity']['r']), c['mid'], a.h, L, a.m)
    if a.body:                                                    # nested cubes round the body, each level's half width given
        r = Wide(bodies(c), Ellipsoid(c['cavity']['c'], c['cavity']['r']), c['bodies'][0]['centre'] if len(c['bodies']) == 1 else c['mid'], [float(x) for x in a.body.split(',')])
        L = r.L
    dc = disc.Disc(r)
    lv = dc.leaves
    cen = census(r, lv)
    dc.assemble()
    sh = np.array([l.vol / l.h**3 for l in lv])
    nt = r.nt
    rec = dict(fmt=2, code='second', case=a.id, tag=a.tag, kind=c['kind'], gap=c['gap'], rig=dict(h=a.h, L=L, m=a.m, finest=r.hk(L), film_cells=c['gap'] / r.hk(L)),
               size=dict(unknowns=dc.n, pieces=len(lv), by_level=[sum(l.k == k for l in lv) for k in range(L + 1)], joined_pairs=len(dc.edges)),
               birth=dict(least_share=float(sh.min()), under=[int((sh < x).sum()) for x in (1e-3, 1e-6, 1e-9, 1e-12, 1e-15)]),
               geometry=dict(closure=float(dc.closure), wet=float(sum(l.vol for l in lv)), **{k: int(v) for k, v in r.stat.items()}), census=cen, arms={}, repeats={})
    tag = a.id + ('__' + a.tag if a.tag else '')

    def write():
        rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        json.dump(rec, open('out/%s.json' % tag, 'w'), default=lambda o: o.item())
    rec['t_assembled'] = time.time() - t0
    F, G, D0 = dc.F, dc.G, dc.D0
    sv = d2.Diag(dc)
    S = Sys(sv)
    rec['t_solver'] = time.time() - t0
    rec['bytes'] = sv.bytes()['total']
    M = sorted(sv.M, key=lambda m: m['least'])
    J = [m for m in M if m['sets'] < m['means']]
    slim = lambda m: {k: m[k] for k in ('key', 'least', 'means', 'sets', 'children', 'functions', 'need', 'short')}
    rec['merges'] = dict(number=len(M), with_join=len(J), two_sets=sum(m['sets'] > 1 for m in M), short=sum(m['short'] > 0 for m in M), weak=[slim(m) for m in J[:4]], least_any=M[0]['least'])
    kept = min([p['least_kept'] for p in sv.PA] + [m['energy_least'] for m in M])
    rec['energy_cut'] = dict(least_kept=kept, left_out=sum(p['left_out'] for p in sv.PA))
    try:
        g = Graph(dc, S.B)
        rec['graph'] = dict(sets=g.nsets, least_pivot=float(g.piv.min()), entries=int(g.lu.L.nnz))
    except Failed as x:
        g = None
        rec['graph'] = dict(failed=str(x))
    write()

    def Er(U, DU=None):
        DU = S.l.Dx(U) if DU is None else DU
        x = F.T @ U
        return D0 - x - x.T + DU.T @ DU
    Ed, nD = None, 1.0
    if not a.fast:
        Ud, pd, info = direct(S, F, G, lambda *x: None)
        DUd = S.l.Dx(Ud)
        Ed = Er(Ud, DUd)
        Ed = 0.5 * (Ed + Ed.T)
        nD = nr(Ed)
        rec['drag_direct'] = Ed.tolist()
        gn = nr(G, axis=0)
        rec['direct'] = dict(residual=info['residual'], last=info['last_corrections'][-1:], against_reaction=float(nr(D0 - F.T @ Ud - G.T @ pd - Ed) / nD), rows=float((nr(S.pj(S.B @ Ud) - G, axis=0) / gn).max()))
        dn = nr(DUd, axis=0)
        far = lambda U: float((nr(S.l.Dx(U - Ud), axis=0) / dn).max())
        rec['start'] = dict(tree=far(sv.start(G)), graph=far(g.start(G)) if g else None)
        del Ud, DUd
    rec['t_direct'] = time.time() - t0
    gk = dict(start=g.start, read=g.read, pj=g.pj) if g else {}
    K = dict(base=(S, {}))
    if g:
        K['gcg'] = (S, dict(gk, back=g.T))
        K['graph'] = (S, gk)
        K['tcg'] = (S, dict(back=g.T))

    def run(arm, seed=0, limit=a.limit):
        T, kw = K[arm]
        f = np.random.default_rng(seed).uniform(1, 2, nt) if seed else np.ones(nt)
        E = Ed * np.outer(f, f) if Ed is not None else None
        rd = lambda U, DU=None: (lambda x: D0 * np.outer(f, f) - x - x.T + DU.T @ DU)((F * f).T @ U)
        return loop(T, F * f, G * f, limit, rd, E, nr(E) if E is not None else 1.0, **kw)
    for arm in (() if a.only else ('gcg',) if a.fast or a.gonly else ('base', 'gcg')):
        if arm not in K:
            continue
        R, U = run(arm)
        rec['arms'][arm] = R
        rec.setdefault('drag', {})[arm] = Er(U).tolist()
        rec['t_' + arm] = time.time() - t0
        write()
        if not a.fast:
            q = run(arm, 1)[0]
            del q['history']
            rec['repeats'][arm] = [q]
            write()
    fails = lambda R: R['steps'] is None or R['rows_stop'] > 1e-8
    if 'gcg' in rec['arms'] and fails(rec['arms']['gcg']) and not a.fast:
        T, kw = K['gcg']                                           # one column at a time: is it the block?
        rec['gcg_single'] = []
        for j in range(nt):
            s = slice(j, j + 1)
            q = loop(S, F[:, s], G[:, s], a.limit, **kw)[0]
            del q['history']
            rec['gcg_single'].append(q)
        write()
    if (a.cause and 'base' in rec['arms'] and fails(rec['arms']['base'])) or a.slowcause or a.only:
        rec['cause'] = {}
        lim = 45

        def three(arm, least=1):
            out = []
            for s in (0, 1, 2):
                q = run(arm, s, lim)[0]
                del q['history']
                out.append(q)
                if len(out) >= least and q['steps'] is None:
                    break
            rec['cause'][arm] = out
            write()
        want = a.only.split(',') if a.only else ['base', 'graph', 'tcg', 'weak:5', 'chase:8', 'kcut', 'strong:5', 'rank:2:8']
        if 'base' in want:
            three('base', 3)
        for arm in ('graph', 'tcg'):
            if g and arm in want:
                three(arm)
        M = sv.M
        for arm in ('weak:5', 'chase:8', 'kcut', 'strong:5', 'rank:2:8'):
            if arm not in want:
                continue
            cut, kc = [], None
            if arm == 'kcut':
                kc = 1e-8
            elif arm.startswith('chase'):
                for _ in range(8):
                    now = d2.Diag(dc, cut, merges_only=True).M if cut else M
                    cut += [tuple(m['key']) for m in d2.picks(now, 'weak:1')]
            else:
                cut = [tuple(m['key']) for m in d2.picks(M, arm)]
            X = Sys(d2.Diag(dc, cut, kc, 'all' if kc else 'patch'))
            K[arm] = (X, {})
            three(arm)
            del K[arm]
        write()
    write()
    x = rec['arms']
    print(a.id, a.tag, 'L', L, 'pieces', len(lv), 'n', dc.n, {k: (v['steps'], '%.1e' % v['floor'], '%.1e' % v['rows_stop'], v['drag_error']) for k, v in x.items() if v['history']}, 'rep', {k: [q['steps'] for q in v] for k, v in rec['repeats'].items()},
          'cause', {k: [q['steps'] for q in v] for k, v in rec.get('cause', {}).items()}, 'peak %.1f' % (rec['peak_bytes'] / 2**30), 't %s' % [round(rec[k]) for k in rec if k.startswith('t_')], '%.0f s' % rec['seconds'], flush=True)


os.makedirs('out', exist_ok=True)
main()
