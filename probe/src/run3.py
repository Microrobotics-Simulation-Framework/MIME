"""run3.py OUT.jsonl key=value ... CASE ...: the arms at 3-D systems. keys: arms, rest, limit, ref (0: no reference)"""
import json, resource, sys, time, traceback
import numpy as np
import scipy.sparse as sp
import levels, maps, corr
from dd import DD, mv
from disc import Disc
from gcases import rig, isbox
from levels import Solver
from parts import Sys3
nr = np.linalg.norm


def cgb(sy, sv, mp, f, psi, gm, limit=45, stop=1e-9, ref=None):
    """block loop of the code, with start, read and put-back by the map"""
    g = mp.data(psi)
    U = mp.meet(g, gm)
    Q = DQ = None
    H, end = [], None
    for k in range(limit + 1):
        DU = sy.A @ U
        rr = mp.rest(f - sy.AT @ DU)
        e = np.maximum(nr(DU, axis=0), 1e-300)
        Z = mp.back(sv.cycle(rr))
        t = (rr * Z).sum(0)
        h = dict(est=float((np.sqrt(np.abs(t)) / e).max()), neg=bool((t < 0).any()), res=float((nr(np.sqrt(sy.di)[:, None] * rr, axis=0) / e).max()), energy=e.tolist())
        if ref is not None:
            h['err'] = float((nr(DU - ref, axis=0) / nr(ref, axis=0)).max())
        H.append(h)
        if not np.isfinite(h['est']) or k == limit or h['est'] < stop and not h['neg']:
            end = k if h['est'] < stop and not h['neg'] else None
            break
        DZ = sy.A @ Z
        if Q is not None:
            for _ in range(2):
                a = DQ.T @ DZ
                Z, DZ = Z - Q @ a, DZ - DQ @ a
        s = nr(DZ, axis=0)
        q, r = np.linalg.qr(DZ / s)
        Q, DQ = np.linalg.solve(r.T, (Z / s).T).T, q
        U = U + Q @ (Q.T @ rr)
    d = mp.T(g - mp.seen(U), gm - sy.Bm @ U)
    H[-1]['rows'] = float((nr(sy.A @ d, axis=0) / e).max())
    return U, H, end


def answer(sy, mp, f, psi, gm, solve, rounds=30):
    """double-double residuals of the system as stored; rows a cut are whole-number combinations of the volume rows"""
    U, s, pm = DD(np.zeros_like(f)), DD(np.zeros((len(mp.q), f.shape[1]))), DD(np.zeros_like(gm))
    nt, h = len(mp.q), []
    for it in range(rounds):
        r = DD(f) - mv(sy.AT, mv(sy.A, U)) - mv(sy.FT, mv(mp.ZT, s)) - mv(sy.BmT, pm)
        c = mv(mp.Z, DD(psi) - mv(sy.F, U))
        g = DD(gm) - mv(sy.Bm, U)
        du, dp = solve(r.f(), np.concatenate([mp.q[:, None] * c.f(), g.f()]))
        U, s, pm = U + DD(du), s + DD(mp.q[:, None] * dp[:nt]), pm + DD(dp[nt:])
        h.append(float((nr(sy.A @ du, axis=0) / nr(sy.A @ U.f(), axis=0)).max()))
        if not np.isfinite(h[-1]) or it > 3 and (h[-1] < 1e-18 or it > 10 and min(h[-5:]) > .3 * min(h[:-5])):
            break
    c = mv(mp.Z, DD(psi) - mv(sy.F, U)).f()
    return U.f(), dict(last=h[-1], best=min(h), rounds=len(h), rows=float((abs(mp.q[:, None] * c).max(0) / nr(sy.A @ U.f(), axis=0)).max()))


def path(sy, a, b):
    """one unit from leaf a to leaf b along a way through the wet parts: whole numbers"""
    ps = np.zeros((sy.m, 1))
    at = [[] for _ in range(sy.nl)]
    for e, (i, j) in enumerate(sy.ends):
        at[i].append((j, e)), at[j].append((i, e))
    prev, todo = {a: None}, [a]
    for i in todo:
        for j, e in at[i]:
            if j not in prev:
                prev[j] = (i, e)
                todo.append(j)
    j = b
    while prev[j] is not None:
        i, e = prev[j]
        ps[e] = 1.0 if sy.ends[e, 0] == i else -1.0
        j = i
    return ps


def routed(sy, cap, g):
    """leaf data as flows along the forest"""
    pa, pe, dep, _ = maps.forest(sy.ends, cap, sy.nl)
    g, y = g.copy(), np.zeros((sy.m, g.shape[1]))
    for i in np.argsort(-dep, kind='stable'):
        if pa[i] >= 0:
            y[pe[i]] = g[i] if sy.ends[pe[i], 0] == i else -g[i]
            g[pa[i]] += g[i]
    return y, abs(g[pa < 0]).max()


def loads(dc, sy, name, cap):
    r = np.random.default_rng(1)
    if not isbox(name):
        y, left = routed(sy, cap, dc.G[::4] / dc.m00[:, None])
        return dict(drag=(dc.F, y, dc.G[sy.rm]))
    u = r.standard_normal((sy.n, 1)) * np.sqrt(sy.di)[:, None]
    o = dict(body=(r.standard_normal((sy.n, 1)) * np.sqrt(sy.diag)[:, None], np.zeros((sy.m, 1)), np.zeros((3 * sy.nl, 1))),
             lift=(np.zeros((sy.n, 1)), sy.F @ u, sy.Bm @ u))
    x = np.array([l.x0[0] + 0.5 * l.h for l in dc.leaves])
    vol = np.array([l.vol for l in dc.leaves])
    a, b = np.nonzero((x < -1) & (vol > 0.01))[0], np.nonzero((x > 1) & (vol > 0.01))[0]
    if name.split(':')[0] not in ('sealed', 'por'):
        o['flux'] = (np.zeros((sy.n, 1)), path(sy, a[0], b[-1]), np.zeros((3 * sy.nl, 1)))
    return o


def main(out, name, arms='cell/cut/tree', rest='', limit=45, ref=1, tag=''):
    t0 = time.time()
    levels.REST = float(rest) if rest else None
    dc = Disc(rig(name))
    import gscene
    seen = gscene.look(dc)
    dc.assemble()
    sv = Solver(dc, lambda *a: None)
    sy = Sys3(dc, sv)
    mg = [x for x in sv.stats if 'most_restoring' in x]
    by = sv.bytes()
    o = dict(look=seen, case=name, rest=rest, tag=tag, n=sy.n, leaves=sy.nl, parts=sy.m, levels=len(sv.lv), L=dc.rig.L, short=sum(x['short'] for x in mg), restoring=max(x['most_restoring'] for x in mg), least_row=min(x['least_row_sv'] for x in mg),
             smallest=float(min(l.vol / l.h**3 for l in dc.leaves)), bytes=by['total'], bytes_treemap=by['T0'] + by['R'], differ=sy.differ, arms={}, ref={}, zero_parts=int((np.diff(sy.F.indptr) == 0).sum()))
    Q = maps.own_part(sy)
    M = {}
    for a in ['cut'] + [a for a in arms.split('/') if a != 'cut']:
        t = time.time()
        try:
            M[a] = maps.Map(sy, a, Q)
        except maps.Failed as x:
            o['arms'][a] = dict(failed=str(x)[:80])
            print(name, a, 'FAILED', x, flush=True)
    cut = M.get('cut')
    LD = loads(dc, sy, name, maps.Map.capacity(sy))
    truth = {}
    if ref and cut is not None:
        sc = sp.vstack([sp.diags(cut.q) @ (cut.Z @ sy.F), sy.Bm]).tocsr()
        C = corr.Corr(sy.A, sc, sv.lv[0])
        for q, (f, ps, gm) in LD.items():
            C.Z = []
            u, inf = answer(sy, cut, f, ps, gm, C)
            truth[q], o['ref'][q] = sy.A @ u, inf
        C.free()
        del C
        print(name, 'reference', o['ref'], '%.0f s' % (time.time() - t0), flush=True)
    for a, mp in M.items():
        if a not in arms.split('/'):
            continue
        rec = o['arms'][a] = dict(asym=maps.asym(sy, sv, mp), **mp.info)
        for q, (f, ps, gm) in LD.items():
            try:
                U, H, end = cgb(sy, sv, mp, f, ps, gm, int(limit), ref=truth.get(q))
            except (np.linalg.LinAlgError, ValueError) as x:
                rec[q] = dict(stop=None, err=9.0, rows=9.0, verdict='mark', broke=str(x)[:60])
                continue
            h = H[-1]
            e = h.get('err')
            st = None if not truth else float(np.max(np.array(H[0]['energy']) / nr(truth[q], axis=0)))
            v = 'mark' if end is None or h['rows'] > 1e-8 or h['res'] > 1e-7 else '?' if e is None else 'right' if e < 1e-8 else 'SILENT'
            rec[q] = dict(stop=end, est=h['est'], rows=h['rows'], res=h['res'], err=e, start=st, verdict=v, energy=h['energy'], hist=[(x['est'], x.get('err')) for x in H], true8=next((i for i, x in enumerate(H) if x.get('err', 1) < 1e-8), None))
            print(f"{name:16} {a:5} {q:4} stop {end} err {e if e is None else '%.1e' % e} rows {h['rows']:.1e} res {h['res']:.1e} start {st if st is None else '%.2f' % st} asym {rec['asym']:.1e} {v}", flush=True)
    o['sec'], o['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    with open(out, 'a') as F:
        F.write(json.dumps(o, default=float) + '\n')


if __name__ == '__main__':
    kw = {}
    for a in sys.argv[2:]:
        if '=' in a:
            k, v = a.split('=')
            kw[k] = v if k in ('arms', 'tag', 'rest') else float(v)
    for a in sys.argv[2:]:
        if '=' not in a:
            try:
                main(sys.argv[1], a, **kw)
            except Exception as x:
                traceback.print_exc()
                with open(sys.argv[1], 'a') as F:
                    F.write(json.dumps(dict(case=a, error=repr(x), **kw)) + '\n')
