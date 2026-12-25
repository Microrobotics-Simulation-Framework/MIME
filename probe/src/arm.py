"""python arm.py OUT set=rows|whole key=value ...: one case, the solvers of one set side by side, one json.
set=rows: the unchanged loop, then the graph start with the rows met again after each step ('meet') and with each correction put back ('back').
set=whole: the penalty with multiplier, r=... Case keys: CASE in base.py. only=a,b picks loops of the first set."""
import gc
import json
import resource
import sys
import time
import numpy as np
import lift
from base import CASE, build
from geom import gauss01
from graph import Failed
from levels import Level, Solver
from loop import block_cg
from mesh import Disc
from more import Sys2, Whole, graph_cg, make_graph, multiplier_cg

nr = np.linalg.norm


def row_sum(dc):
    """the mean rows summed over all leaves: zero when every function's flux is the same seen from both sides of every face"""
    s = np.zeros(dc.n)
    for i, c in enumerate(dc.cols):
        np.add.at(s, c, dc.one[4 * i:4 * i + 4] @ dc.B[i])
    return float(abs(s).max())


def first(H, whole=1e-8, rows=1e-10):
    return next((k for k, h in enumerate(H) if h['whole'] < whole and h['rows'] < rows), None)


def main(out, c, kind, r, only, limit, other=False):
    t0 = time.time()
    log = lambda *a: print('[%6.1f]' % (time.time() - t0), *a, flush=True)
    peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    rec = dict(case=c, lift='h Phi_b w' if other else 'Phi_b / Phi', set=kind, r=r, runs={}, peak={})

    def write():
        rec['seconds'], rec['peak_bytes'] = time.time() - t0, peak()
        with open(out, 'w') as f:
            json.dump(rec, f, indent=0, default=lambda o: o.tolist())
    geo, tree = build(c)
    if other:
        geo.fields = lambda X, h: lift.fields(geo, X, h)
    geo.vr = (gauss01(c['nq'] + 2), gauss01(c['nq']))
    Level.fix, Level.cutjoin = c['fix'] == 1, c['cutjoin']
    dc = Disc(tree, bool(c['split']))
    dc.assemble()
    dc.fl = dc.q = None
    gc.collect()
    lv = np.array([q[0] for q in dc.cells])
    rec.update(unknowns=dc.n, pieces=len(dc.cells), by_level=[int((lv == k).sum()) for k in range(tree.L + 1)], lost_face=dc.lost, cells_with_two_bits=dc.twobit, tied=getattr(dc.mesh, 'tied', 0),
               level_jump=int(max(abs(lv[a] - lv[b]) for a, b in dc.edges)), net=float(abs(dc.one @ dc.Graw).max() / nr(dc.Graw)), least_share=float(min(dc.area.values())))
    rec['row_sum'] = row_sum(dc)
    rec['peak']['system'] = peak()
    log({k: rec[k] for k in ('unknowns', 'pieces', 'by_level', 'level_jump', 'net', 'least_share', 'row_sum')})
    write()

    def put(tag, U, p, H, t, **k):
        f = first(H)
        at = H[-1 if f is None else f]
        E, R, M = (dc.D0 + H[-1][q] for q in ('E', 'R', 'M')) if 'M' in H[-1] else (dc.D0 + H[-1]['E'], dc.D0 + H[-1]['R'], None)
        nE = nr(E)
        d = dict(steps=f, steps_whole=next((i for i, h in enumerate(H) if h['whole'] < 1e-8), None), steps_scaled=next((i for i, h in enumerate(H) if h['scaled'] < 1e-8), None),
                 steps_rows=next((i for i in range(len(H)) if all(h['rows'] < 1e-10 for h in H[i:])), None), run=len(H) - 1, least_whole=min(h['whole'] for h in H), whole=H[-1]['whole'], rows=H[-1]['rows'], rows_at=at['rows'],
                 E=E, R=R, M=M, asym_R=nr(R - R.T) / 2 / nE, E_against_R=nr(E - R) / nE, least_eig=float(np.linalg.eigvalsh((E + E.T) / 2)[0] / nE) if np.isfinite(E).all() else None,
                 history=[[h['whole'], h['scaled'], h['rows']] for h in H], E_steps=[dc.D0 + h['E'] for h in H], seconds=time.time() - t, **k)
        if 'norm' in H[0]:
            d['start_norm'] = float((H[0]['norm'] / H[-1]['norm']).max())
        rec['runs'][tag] = d
        rec['peak'][tag] = peak()
        write()
        log(tag, {q: d[q] for q in ('steps', 'steps_whole', 'steps_scaled', 'steps_rows', 'run', 'least_whole', 'rows', 'asym_R', 'E_against_R')}, 'peak %.2f GiB' % (peak() / 2**30), k)
    if kind == 'whole':
        sv = Whole(dc, r, lambda *a: None)
        rec['levels'], rec['bytes'] = sv.stats, sv.bytes()
        rec['peak']['build'] = peak()
        log('built', rec['bytes']['total'] / 2**30, 'GiB')
        S = Sys2(sv)
        t = time.time()
        U, p, H, moved = multiplier_cg(S, dc.F, dc.G, limit=limit or 90, log=log)
        put('multiplier', U, p, H, t, moved=moved)
        return
    sv = Solver(dc, lambda *a: None)
    rec['levels'], rec['bytes'] = sv.stats, sv.bytes()
    rec['peak']['build'] = peak()
    log('built', rec['bytes']['total'] / 2**30, 'GiB')
    S = Sys2(sv)
    if 'tree' in only:
        t = time.time()
        U, p, H = block_cg(S, dc.F, dc.G, limit=c['limit'], keep=False, log=log, clean=c['fix'] == 2)
        put('tree', U, p, H, t)
    try:
        g = make_graph(dc, S.B)
    except Failed as e:
        rec['graph'] = dict(failed=str(e))
        write()
        return
    x = np.random.default_rng(3).standard_normal(dc.G.shape)
    x = g.pj(x)
    y = np.random.default_rng(4).standard_normal(dc.F.shape) * np.sqrt(dc.diag)[:, None]
    u = g.T(x)
    lost = lambda a, v: float(abs(g.pj(a - S.B @ v)).max() / abs(a).max())
    v = g.T(dc.G)
    rec['graph'] = dict(g.size(), sets=g.nsets, set_sizes=np.bincount(g.set).tolist() if g.nsets < 50 else None, least_pivot=float(g.piv.min()), own_condition=g.koo,
                        rows_one_pass=lost(dc.G, v), rows_two_passes=lost(dc.G, v + g.T(dc.G - S.B @ v)), white_one_pass=lost(x, u),
                        transpose=float(abs((u * y).sum() - (x * g.Tt(y)).sum()) / (nr(u * np.sqrt(dc.diag)[:, None]) * nr(y / np.sqrt(dc.diag)[:, None]))),
                        net_a_set=float(abs(g.O.T @ dc.G).max() / nr(dc.G)))
    log(rec['graph'])
    for m in ('meet', 'back', 'settled', 'meetsettled'):
        if m in only:
            t = time.time()
            U, p, H = graph_cg(S, dc.F, dc.G, g, 'meet' if m.startswith('meet') else 'back', limit=limit or 60, log=log, settled='settled' in m)
            put(m, U, p, H, t, passes=H[0]['passes'])


if __name__ == '__main__':
    c, o = dict(CASE), dict(set='rows', r='1e4', only='tree,meet,back,settled', limit='0', lift='0')
    for a in sys.argv[2:]:
        k, v = a.split('=')
        if k in o:
            o[k] = v
        else:
            c[k] = type(CASE[k])(float(v)) if not isinstance(CASE[k], str) else v
    main(sys.argv[1], c, o['set'], float(o['r']), o['only'].split(','), int(o['limit']), o['lift'] == '1')
