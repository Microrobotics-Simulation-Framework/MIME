"""m3.py KIND:GAP:SEED [--arm base|weak:N|strong:N|kcut:V:all|kcut:V:patch] [--seeds N] [--loads] [--L n]: one case of the shape scenes, one record out/<case>[__arm].json.
The solver (levels, loop) is unchanged; geom, parts and disc are the general layer; d2 holds the diagnostic arms."""
import argparse, json, os, resource, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('case')
ap.add_argument('--arm', default='base')
ap.add_argument('--seeds', type=int, default=0)
ap.add_argument('--limit', type=int, default=60)
ap.add_argument('--loads', action='store_true')
ap.add_argument('--h', type=float, default=1.0)
ap.add_argument('--L', type=int)
a = ap.parse_args()
KIND, GAP, SEED = a.case.split(':')
a.case = '%s_%s_%s' % (KIND, GAP.replace('.', ''), SEED)
import scipy.ndimage as nd
import disc, d2
from cases import scene
from loop import Sys, direct


def bits(r, lf, n=16):
    """number of separate wet bits of a leaf, by n^3 samples."""
    t = (np.arange(n) + 0.5) / n
    X = lf.x0 + lf.h * np.stack(np.meshgrid(t, t, t, indexing='ij'), -1).reshape(-1, 3)
    wet = r.cavity.dist(X)[0] < 0
    for p in r.parts:
        wet &= p.dist(X)[0] > 0
    return nd.label(wet.reshape(n, n, n))[1]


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
    L = a.L or 3
    rig, info = scene(KIND, float(GAP), int(SEED), h=a.h, L=L)
    dc = disc.Disc(rig)
    dc.assemble()
    lv = dc.leaves
    sh = np.array([l.vol / l.h**3 for l in lv])
    fin = rig.hk(L)
    fw = [q[0][1].sum() / k[1]**2 for k, q in rig.faces.items()]
    nbit = [bits(rig, l) for l in lv if l.touch]
    nt = rig.nt
    rec = dict(fmt=1, code='second', case=a.case, group='shape_' + KIND, arm=a.arm, shape=dict(kind=KIND, gap=float(GAP), bodies=[p for b in info['bodies'] for p in b], owner=rig.owner.tolist(), spin_centres=info['spin_centres'],
               spin_lengths=info['spin_lengths'], cavity=dict(centre=info['off'], radius=7.0), d=info['d']), rig=dict(h=a.h, L=L, m=3.0, finest=fin, film_cells=float(GAP) / fin),
               size=dict(unknowns=dc.n, rows=4 * len(lv), pieces=len(lv), by_level=[sum(l.k == k for l in lv) for k in range(L + 1)], joined_pairs=len(dc.edges)),
               birth=dict(least_share=float(sh.min()), level=int(lv[int(sh.argmin())].k), under=[int((sh < x).sum()) for x in (1e-3, 1e-6, 1e-9, 1e-12, 1e-15)]), wet_face_least=float(min(f for f in fw if f > 0)),
               geometry=dict(closure=dc.closure, pieces_in_bits=int(sum(x > 1 for x in nbit)), volume=float(sum(l.vol for l in lv)), **{k: int(v) for k, v in rig.stat.items()}))
    out = 'out/%s%s.json' % (a.case, '' if rec['arm'] == 'base' else '__' + rec['arm'].replace(':', '_'))

    def write():
        rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        json.dump(rec, open(out, 'w'), indent=0, default=lambda o: o.item())
    kind, *arg = a.arm.split(':')
    cut = []
    if kind in ('weak', 'strong', 'rank', 'both'):
        J = d2.picks(d2.Diag(dc, merges_only=True).M, 'weak:' + arg[0] if kind == 'both' else a.arm)
        cut = [tuple(m['key']) for m in J]
        rec['cut_merges'] = [{k: m[k] for k in ('key', 'least', 'means', 'sets', 'children', 'mean_share')} for m in J]
    kc, where = (float(arg[0]), arg[1]) if kind == 'kcut' else (float(arg[1]), 'all') if kind == 'both' else (None, 'patch')
    sv = d2.Diag(dc, cut, kc, where)
    S = Sys(sv)
    M = sorted(sv.M, key=lambda m: m['least'])
    J = [m for m in M if m['sets'] < m['means']]
    rec['merges'] = dict(number=len(M), with_join=len(J), two_sets=sum(m['sets'] > 1 for m in M), short=sum(m['short'] > 0 for m in M), under=[sum(m['least'] < 10.0**-e for m in M) for e in (2, 3, 4, 5, 6, 8)])
    slim = lambda m: {k: m[k] for k in ('key', 'least', 'next_value', 'means', 'sets', 'children', 'functions', 'mean_share', 'energy_least', 'short')}
    if J:
        rec['weakest_join'] = slim(J[0])
        rec['weak_joins'] = [slim(m) for m in J[1:4]]
    rec['least_row_any'] = M[0]['least']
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
    U0 = sv.start(G)
    rec['start'] = dict(distance=dist(U0), rows=rowsleft(U0, G))
    rr = F - S.K(U0)
    rr = rr - S.BT @ S.pj(sv.treeT(rr))
    rec['one_cycle'] = rowsleft(sv.cycle(rr), 0 * G)
    rec['loads'] = {}
    R, U = loop(S, F, G, a.limit, Er, Ed, nD)
    R['energy_error'] = dist(U)
    rec['loads']['six'] = R
    write()
    if a.loads and a.arm == 'base':
        for j in range(nt):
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
        f = np.random.default_rng(q).uniform(1, 2, nt)
        Eq = Ed * np.outer(f, f)
        R, _ = loop(S, F * f, G * f, a.limit, reader(F * f, D0 * np.outer(f, f)), Eq, np.linalg.norm(Eq))
        del R['history']
        rec['repeats'].append(R)
    write()
    x = rec['loads']['six']
    print(a.case, rec['arm'], 'steps', x['steps'], x['reason'], 'floor %.1e' % x['floor'], 'rows %.1e' % x['rows_stop'], 'drag %.1e' % x['drag_error'], 'join %.1e' % (J[0]['least'] if J else 1), 'dist %.1e' % rec['start']['distance'], 'kept %.1e' % kept[0],
          'one %.1e' % rec['one_cycle'], 'rep', [r['steps'] for r in rec['repeats']], 'loads', {k: v['steps'] for k, v in rec['loads'].items()}, '%.0f s' % rec['seconds'], flush=True)


main()
