"""m2.py CASE [--arm base|weak:N|strong:N|kcut:V:all|kcut:V:patch] [--seeds N] [--plant SEED:EPS] [--strongcut] [--limit 60]: one case, one record out/CASE[__arm].json.
The solver (disc, levels, loop) is unchanged; d2 holds the diagnostic arms. --plant (control): in one merge with a join inside, the functions that reach the
mean difference of the joined pair are made weak by EPS."""
import argparse, json, os, resource, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('case')
ap.add_argument('--arm', default='base')
ap.add_argument('--seeds', type=int, default=0)
ap.add_argument('--limit', type=int, default=60)
ap.add_argument('--plant')
ap.add_argument('--L', type=int)
ap.add_argument('--dissect', action='store_true', help='absolute row values, share of the start by merge, where one cycle makes its rows')
ap.add_argument('--noloop', action='store_true')
a = ap.parse_args()
c = json.load(open('cases.json'))[a.case]
os.environ['BODY_R'] = str(c['a'])
import geom, disc, levels, d2
from geom import Rig, f_exact
from loop import Sys, count, direct


class RigR(Rig):
    wetmin = 1.0

    def face_quad(self, x0, s, d):
        w, b = super().face_quad(x0, s, d)
        if len(w[1]):
            q = w[1].sum() / s**2
            if 0 < q < self.wetmin:
                self.wetmin = float(q)
        return w, b


# ---- planted weak join: control of the sorter
PL = {}
plain_local, plain_spec = levels.Level.local, d2.spectrum


def planted(l, C, cs, rows, Q):
    """(F', Q g F') with the planted weakness, or None if this is not the planted merge"""
    if l.K != PL.get('K') or tuple(int(x) for x in cs) != PL['cs'] or len(C) != PL['n']:
        return None
    A, _ = l.root(C, cs)
    n = len(C)
    if len(A) < n:
        A = np.concatenate([A, np.zeros((n - len(A), n))])
    s = np.linalg.norm(A, axis=0)
    s = 1 / np.where(s > 0, s, 1)
    _, sa, Vt = np.linalg.svd(np.linalg.qr(A * s, mode='r'))
    keep = sa > levels.KCUT * sa[0]
    F = s[:, None] * (Vt[keep].T / sa[keep])
    g = l.G[rows][:, C].toarray() @ F
    b = PL['d'] @ g
    b /= np.linalg.norm(b)
    N = np.linalg.svd(g)[2]
    w = N[-1] - b * (b @ N[-1])
    w /= np.linalg.norm(w)
    R = np.linalg.svd(np.stack([b, w]))[2][2:]                    # the rest
    e = PL['eps']
    W = np.concatenate([R, ((w + e * b) / np.hypot(1, e))[None]]).T
    return F @ W, Q @ g @ W, sa, Vt, keep


def local(l, C, cs, rows, Q, restore=False):
    p = planted(l, C, cs, rows, Q) if PL and restore else None
    out = plain_local(l, C, cs, rows, Q, restore)
    if p is None:
        return out
    F, g = p[:2]
    U, sv, Vm = np.linalg.svd(g)
    rk = int((sv > levels.RTOL * sv[0]).sum())
    T = F @ (Vm[:rk].T / sv[:rk]) @ (U[:, :rk].T @ Q)
    out[3].update(rk=rk, svmin=float(sv[rk - 1] / sv[0]))
    return F @ Vm[rk:].T, T, out[2], out[3]


def spectrum(l, C, cs, rows, Q):
    p = planted(l, C, cs, rows, Q) if PL else None
    if p is None:
        return plain_spec(l, C, cs, rows, Q)
    U, sv, _ = np.linalg.svd(p[1])
    return sv, Q.T @ U[:, -1], p[2], p[3], p[4]


ABS = []


def stash(l, C, cs, rows, Q):
    out = INNER(l, C, cs, rows, Q)
    sv = out[0]
    ABS.append((float(sv[0]), float(sv[len(Q) - 1]) if len(sv) >= len(Q) else 0.0))
    return out


def build(dc, cut, kc=None, where='patch', merges_only=False):
    """a build with the absolute row values and the share of the start of every merge"""
    ABS.clear()
    D = d2.Diag(dc, cut, kc, where, merges_only)
    for m, v in zip(D.M, ABS):
        m['top_abs'], m['least_abs'] = v
    r = dc.G
    tot = 0.0
    for i, (l, T, R) in enumerate(zip(D.lv, D.Tt, D.R)):
        x = T @ r
        y = (l.Dx(x)**2).sum(1)
        tot += float(y.sum())
        for m in D.M:
            if m['lev'] == i:
                m['energy'] = float(sum(y[l.off[j]:l.off[j + 1]].sum() for j in m['ch']))
        r = R @ (r - l.G @ x)
    tot += float((D.lv[-1].Dx(D.T0 @ r)**2).sum())
    for m in D.M:
        m['share'] = m['energy'] / tot
    return D


def choose(M, spec):
    kind, *n = spec.split(':')
    J = [m for m in M if m['sets'] < m['means']]
    if kind == 'abs':
        return sorted(J, key=lambda m: m['least_abs'])[:int(n[0])]
    if kind == 'share':
        return sorted(J, key=lambda m: -m['share'])[:int(n[0])]
    return d2.picks(M, spec)


def loop(S, F, G, limit, Er, Ed, nD, stop=1e-10, more=4):
    """the block loop of the solver, line for line, with the drag read at every step; ends 4 steps after the stop, at 1e-10 or at the limit"""
    sv = S.sv
    S.norms(F, G)
    U = sv.start(G)
    Q = DQ = None
    H, t0, at, why, hit = [], None, None, 'limit', None
    US = None
    for k in range(limit + 1):
        DU = S.l.Dx(U)
        KU = S.l.Dty(DU)
        rr = F - KU
        p = S.pj(sv.treeT(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        if not np.isfinite(w):
            why = 'broke'
            break
        H.append([w, sc, rows, float(np.linalg.norm(Er(U, DU) - Ed) / nD)])
        if w < 1e-8 and hit is None:
            hit, why, US = k, 'stopped', U
        if w < stop or k == limit or (hit is not None and k >= hit + more):
            break
        Z = sv.cycle(rr)
        t = (rr * Z).sum(0)
        t0 = t if t0 is None else t0
        if at is None and (t < 1e-24 * t0).all():
            at = k
        DZ = S.l.Dx(Z)
        if Q is not None:
            for _ in range(2):
                q = DQ.T @ DZ
                Z = Z - Q @ q
                DZ = DZ - DQ @ q
        s = np.linalg.norm(DZ, axis=0)
        try:
            q, r = np.linalg.qr(DZ / s)
            Q = np.linalg.solve(r.T, (Z / s).T).T
        except np.linalg.LinAlgError:
            why = 'broke' if hit is None else why
            break
        DQ = q
        U = U + Q @ (Q.T @ rr)
    ks = next((k for k, h in enumerate(H) if h[1] < 1e-8), None)
    e = H[hit] if hit is not None else H[-1]
    R = dict(steps=hit, reason=why, steps_scaled=ks, quit_at=at, rows_start=H[0][2], rows1=H[min(1, len(H) - 1)][2], rows_stop=e[2], rows_worst=max(h[2] for h in H), floor=min(h[0] for h in H),
             floor_step=int(np.argmin([h[0] for h in H])), run=len(H) - 1, drag_error=e[3], drag_error_scaled=H[ks][3] if ks is not None else None, history=H)
    return R, (US if US is not None else U)


def main():
    t0 = time.time()
    L = a.L or c['L']
    ecc = c['b'] - c['a'] - c['gap']
    if c['group'] == 'known':
        ecc = c['ecc']
    rig = RigR(c['off'], c['d'], ecc, c['h'], L, c['m'])
    dc = disc.Disc(rig)
    dc.assemble()
    lv = dc.leaves
    sh = np.array([l.vol / l.h**3 for l in lv])
    fin = rig.hk(L)
    rec = dict(fmt=1, code='second', case=a.case, group=c['group'], arm=a.arm + (':plant' if a.plant else ''), shape=dict(kind='spheres', a=c['a'], b=c['b'], off=c['off'], d=c['d'], ecc=ecc, gap=c['gap']),
               rig=dict(h=c['h'], L=L, m=c['m'], finest=fin, film_cells=c['gap'] / fin), size=dict(unknowns=dc.n, rows=4 * len(lv), pieces=len(lv), by_level=[sum(l.k == k for l in lv) for k in range(L + 1)], joined_pairs=len(dc.edges)),
               birth=dict(least_share=float(sh.min()), level=int(lv[int(sh.argmin())].k), under=[int((sh < x).sum()) for x in (1e-3, 1e-6, 1e-9, 1e-12, 1e-15)]), wet_face_least=rig.wetmin)
    out = 'out/%s%s.json' % (a.case, '' if rec['arm'] == 'base' else '__' + rec['arm'].replace(':', '_').replace(',', '+') + ('__dis' if a.noloop else ''))

    def write():
        rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        json.dump(rec, open(out, 'w'), indent=0, default=lambda o: o.item())
    if a.plant:
        sd, eps = a.plant.split(':')
        # candidates: merges with exactly one join too many for their sets, whose own values are healthy, with spare functions
        D = d2.Diag(dc, merges_only=True)
        J = [m for m in D.M if m['means'] == 2 and m['sets'] == 1 and m['least'] > 1e-3 and m['functions'] >= m['need'] + 8]
        m = J[int(np.random.default_rng(int(sd)).integers(len(J)))]
        l = D.lv[m['lev']]
        rows = [r for i in m['ch'] for r in l.crow[i]]
        mr = [i for i, r in enumerate(rows) if l.mean[r]]
        d = np.zeros(len(rows))
        d[mr[0]], d[mr[1]] = np.sqrt(l.wt[rows[mr[1]]]), -np.sqrt(l.wt[rows[mr[0]]])
        PL.update(K=l.K, cs=tuple(m['ch']), n=m['functions'], d=d / np.linalg.norm(d), eps=float(eps))
        levels.Level.local, d2.spectrum = local, spectrum
        rec['plant'] = dict(key=m['key'], before=m['least'], eps=float(eps), candidates=len(J))
    global INNER
    INNER = d2.spectrum
    d2.spectrum = stash
    cut, kc, where = [], None, 'patch'
    for part in a.arm.split(','):
        kind, *arg = part.split(':')
        if kind == 'kcut':
            kc, where = float(arg[0]), arg[1]
        elif kind in ('swapstart', 'swapcycle'):                  # start from one build, cycle and projection from the other
            for _ in range(int(arg[0])):
                cut += [tuple(m['key']) for m in choose(build(dc, cut, merges_only=True).M, 'abs:1')]
        elif kind == 'chase':                                     # N rounds: build, cut the join with the least absolute value there and then
            for _ in range(int(arg[0])):
                J = choose(build(dc, cut, merges_only=True).M, 'abs:1')
                cut += [tuple(m['key']) for m in J]
                rec.setdefault('cut_merges', []).extend({k: m[k] for k in ('key', 'least', 'least_abs', 'share', 'means', 'sets', 'children')} for m in J)
        elif kind != 'base':
            J = choose(build(dc, [], merges_only=True).M, part)
            cut += [tuple(m['key']) for m in J]
            rec['cut_merges'] = [{k: m[k] for k in ('key', 'least', 'least_abs', 'share', 'means', 'sets', 'children', 'mean_share')} for m in J]
    if kind == 'swapstart':
        other = build(dc, cut, merges_only=True)
        sv = build(dc, [], kc, where)
        sv.start = other.start
    elif kind == 'swapcycle':
        other = build(dc, [], merges_only=True)
        sv = build(dc, cut, kc, where)
        sv.start = other.start
    else:
        sv = build(dc, cut, kc, where)
    S = Sys(sv)
    M = sorted(sv.M, key=lambda m: m['least'])
    J = [m for m in M if m['sets'] < m['means']]
    rec['merges'] = dict(number=len(M), with_join=len(J), two_sets=sum(m['sets'] > 1 for m in M), short=sum(m['short'] > 0 for m in M), under=[sum(m['least'] < 10.0**-e for m in M) for e in (2, 3, 4, 5, 6, 8)])
    slim = lambda m: {k: m[k] for k in ('key', 'least', 'least_abs', 'share', 'need', 'next_value', 'means', 'sets', 'children', 'functions', 'mean_share', 'energy_least', 'short')}
    if J:
        rec['weakest_join'] = slim(J[0])
        rec['weak_joins'] = [slim(m) for m in J[1:4]]
    rec['least_row_any'] = M[0]['least']
    if J:
        rec['weakest_abs'] = [slim(m) for m in sorted(J, key=lambda m: m['least_abs'])[:4]]
        rec['largest_share'] = [slim(m) for m in sorted(sv.M, key=lambda m: -m['share'])[:4]]
    P = sorted(sv.PA, key=lambda p: p['least_kept'])
    kept = min([(p['least_kept'], p['level'], 'patch') for p in P] + [(m['energy_least'], m['key'][0] + 1, 'merge') for m in M])
    rec['energy_cut'] = dict(least_kept=kept[0], distance=kept[0] / (kc or 1e-10), level=kept[1], where=kept[2], under_1e8=sum(p['under_1e8'] for p in P), left_out=sum(p['left_out'] for p in P), largest_left_out=max(p['largest_left_out'] for p in P),
                             own_share=P[0]['weakest']['own_share'], patch_least_row=min(p['least_row'] for p in P), by_level=[[p['level'], p['least_kept']] for p in sv.PA])
    rec['last_level'] = {k: sv.last[k] for k in ('n', 'rk', 'sets', 'cut', 'smin', 'svmin') if k in sv.last}
    rec['last_level']['need'] = int(S.sv.lv[-1].G.shape[0] - sv.last['sets'])
    rec['bytes'] = sv.bytes()
    write()
    F, G, D0 = dc.F, dc.G, dc.D0
    Ud, pd, info = direct(S, F, G, lambda *x: None)
    rec['direct'] = {k: info[k] for k in ('residual', 'rounds', 'last_corrections', 'groups', 'least_scaled')}
    DUd = S.l.Dx(Ud)
    dn = np.linalg.norm(DUd, axis=0)

    def reader(F, D0):
        def Er(U, DU=None):
            DU = S.l.Dx(U) if DU is None else DU
            x = F.T @ U
            return D0 - x - x.T + DU.T @ DU
        return Er
    Er = reader(F, D0)
    Ed = Er(Ud, DUd)
    Ed = 0.5 * (Ed + Ed.T)
    nD = np.linalg.norm(Ed)
    Rd = D0 - F.T @ Ud - G.T @ pd
    rec['drag_direct'] = Ed.tolist()
    rec['direct']['reaction_against_energy'] = float(np.linalg.norm(Rd - Ed) / nD)
    gn = np.linalg.norm(G, axis=0)
    rowsleft = lambda U, g: float((np.linalg.norm(S.pj(S.B @ U) - g, axis=0) / gn).max())
    rec['direct']['rows'] = rowsleft(Ud, G)
    dist = lambda U: float((np.linalg.norm(S.l.Dx(U - Ud), axis=0) / dn).max())
    fx = f_exact(ecc, c['a'], c['b'])
    d = np.array(c['d'])
    f = d @ Ed[:3, :3] @ d
    rec['drag_exact_axial'], rec['drag_axial_error'] = fx, float(f / fx - 1)
    U0 = sv.start(G)
    rec['start'] = dict(distance=dist(U0), rows=rowsleft(U0, G))
    rr = F - S.K(U0)
    rr = rr - S.BT @ S.pj(sv.treeT(rr))
    rec['one_cycle'] = rowsleft(sv.cycle(rr), 0 * G)
    if a.dissect:
        seen = []
        Z = d2.cycle_seen(sv, rr, seen)
        g = S.pj(S.B @ Z)
        e = ((g / gn)**2).reshape(len(lv), 4, -1).sum(2)
        pl = e.sum(1)
        o = np.argsort(-pl)[:4]

        def rank(i, key):
            return sorted((q for q, m in enumerate(sorted(J, key=key)) if lv[i].k >= m['key'][0] and tuple(int(x) >> (lv[i].k - m['key'][0]) for x in lv[i].I) == tuple(m['key'][1:])))[:3]
        rec['dissect'] = dict(made=[[k] + [x / float(gn.max()) for x in v] for k, *v in seen[::-1]], mean_share=float(e[:, 0].sum() / e.sum()),
                              leaves=[dict(cell=[lv[i].k] + [int(x) for x in lv[i].I], share=float(pl[i] / pl.sum()), volume=float(sh[i]), box=[float(x) for x in lv[i].l / lv[i].h], ranks_abs=rank(i, lambda m: m['least_abs']), ranks_rel=rank(i, lambda m: m['least'])) for i in o],
                              patches=[dict(level=p['level'], least_kept=p['least_kept'], cells=p['weakest']['cells'], own=p['weakest']['own_share']) for p in sv.PA])
    rec['loads'] = {}
    if a.noloop:
        write()
        return print(a.case, 'dissected %.0f s' % rec['seconds'], flush=True)
    R, U = loop(S, F, G, a.limit, Er, Ed, nD)
    R['energy_error'] = dist(U)
    rec['loads']['six'] = R
    write()
    if c.get('loads') and a.arm == 'base' and not a.plant:
        for j in range(6):
            s = slice(j, j + 1)
            R, _ = loop(S, F[:, s], G[:, s], a.limit, reader(F[:, s], D0[s, s]), Ed[s, s], abs(Ed[j, j]))
            rec['loads']['m%d' % j] = R
        for s in (1, 2):
            g = np.random.default_rng(s)
            zu, zp = g.standard_normal(dc.n)[:, None], dc.pj(g.standard_normal(4 * len(lv)))[:, None]
            Fw, Gw = S.K(zu) + S.BT @ zp, dc.pj(S.B @ zu)
            E = reader(Fw, np.zeros((1, 1)))
            R, U = loop(S, Fw, Gw, a.limit, E, E(zu), float((S.l.Dx(zu)**2).sum()))
            R['energy_error'] = float(np.linalg.norm(S.l.Dx(U - zu)) / np.linalg.norm(S.l.Dx(zu)))
            rec['loads']['white%d' % s] = R
        write()
    rec['repeats'] = []
    for q in range(1, a.seeds + 1):
        f = np.random.default_rng(q).uniform(1, 2, 6)
        Eq = Ed * np.outer(f, f)
        R, _ = loop(S, F * f, G * f, a.limit, reader(F * f, D0 * np.outer(f, f)), Eq, np.linalg.norm(Eq))
        del R['history']
        rec['repeats'].append(R)
    write()
    x = rec['loads']['six']
    print(a.case, rec['arm'], 'steps', x['steps'], x['reason'], 'floor %.1e' % x['floor'], 'rows %.1e' % x['rows_stop'], 'drag %.1e' % x['drag_error'], 'join %.1e' % (J[0]['least'] if J else 1), 'dist %.1e' % rec['start']['distance'], 'kept %.1e' % kept[0],
          'one %.1e' % rec['one_cycle'], 'rep', [r['steps'] for r in rec['repeats']], 'loads', {k: v['steps'] for k, v in rec['loads'].items()}, '%.0f s' % rec['seconds'], flush=True)


main()
