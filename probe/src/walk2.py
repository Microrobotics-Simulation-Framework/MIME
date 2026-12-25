"""python walk2.py OX OY OZ DX DY DZ ECC L OUT: live bytes by part, process memory and numbers read a step; the state as kept and the compact states."""
import gc
import json
import os
import pickle
import subprocess
import sys
import time
import tracemalloc
import numpy as np
import levels
from walk import walk, rss, reset_peak, peak
from geom import Rig
from disc import Disc
from loop import Sys, block_cg, count
from comp2 import Compact, CSys, lean_cg

rec, ES = {}, []
_tr = levels.transfer


def tr(*a):
    E = _tr(*a)
    ES.append(E)
    return E


levels.transfer = tr


def touched(sv):
    o = dict(roots=0, rows=0, patch=0, transfers=0, restoring=0, row_maps=0)
    for i, l in enumerate(sv.lv):
        D, last = sum(d.size for d in l.D), i == len(sv.lv) - 1
        o['patch'] += (2 if last else 4) * sum(Y.size for _, Y, _ in sv.patch[i])
        if i == 0:
            o['roots'] += 3 * D
            o['rows'] += l.G.nnz
        if last:
            o['restoring'] += sv.T0.size
            continue
        o['roots'] += 2 * D + 4 * sum(len(l.D[c]) * len(lc) for _, _, q in sv.patch[i] for c, lc, _ in q)
        o['transfers'] += 3 * sv.P[i].nnz
        o['restoring'] += 2 * sv.Tt[i].nnz
        o['rows'] += l.G.nnz
        o['row_maps'] += sv.R[i].nnz
    o['total'] = sum(o.values())
    return o


def parts(sv, S, dc):
    lv = sv.lv
    return [('leaf roots', lv[0].D), ('coarse roots', [l.D for l in lv[1:]]), ('rows', [l.G for l in lv]), ('transposed rows', S.BT), ('transfers', sv.P), ('restoring maps', sv.Tt), ('row maps', sv.R),
            ('last level map', sv.T0), ('patch factors', [[p[1] for p in q] for q in sv.patch]), ('patch lists', sv.patch), ('column lists', [l.cols for l in lv]),
            ('graph and supports', [[l.adj, l.edges, l.S, l.crow, l.cells] for l in lv]), ('levels, other', lv), ('solver, other', sv), ('leaf rows, dense copy', dc.B), ('discretisation, other', dc)]


def loop(S, F, G, limit, **k):
    return block_cg(S, F, G, limit=limit, keep=False, **k)


def fmt(w):
    d = {k: dict(arrays=v[0], other=v[1], count=v[2]) for k, v in w.items()}
    d['total'] = sum(v[0] + v[1] for v in w.values())
    return d


def measure(tag, S, F, G, base, roots):
    w = fmt(walk(roots))
    r = dict(walk=w, kept_rss=rss() - base)
    reset_peak()
    loop(S, F, G, 3)
    r['loop_peak_rss'] = peak() - base
    tracemalloc.start()
    loop(S, F, G, 3)
    r['loop_blocks'] = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    r['walk_plus_blocks_over_peak'] = (w['total'] + r['loop_blocks']) / r['loop_peak_rss']
    r['walk_over_kept'] = w['total'] / r['kept_rss']
    rec[tag] = r
    print(tag, {k: ('%.3e' % v if not isinstance(v, dict) else '%.3e' % v['total']) for k, v in r.items()}, flush=True)


def run(tag, S, F, G, D0, ref=None, limit=30):
    U, p, H = loop(S, F, G, limit)
    E = H[-1]['E'] + D0
    q = dict(steps=count(H, 'whole'), run=len(H) - 1, floor=min(h['whole'] for h in H), rows=[h['rows'] for h in H], whole=[h['whole'] for h in H], E=E.tolist())
    if ref is not None:
        q['drag_against_kept'] = float(np.linalg.norm(E - ref) / np.linalg.norm(ref))
    rec['run ' + tag] = q
    print(tag, q['steps'], q['run'], '%.1e' % q['floor'], 'rows %.1e' % max(q['rows']), q.get('drag_against_kept'), flush=True)
    return E, H


def main(off, d, ecc, L, out, h=1., m=3.):
    t0 = time.time()
    q = Disc(Rig(off, d, 3.9, 2., 1, 2.))
    q.assemble()
    sv = levels.Solver(q, lambda *a: None)
    loop(Sys(sv), q.F, q.G, 3)
    del q, sv
    ES.clear()
    base = rss()
    reset_peak()
    dc = Disc(Rig(off, d, ecc, h, L, m))
    dc.assemble()
    sv = levels.Solver(dc, lambda *a: None)
    S = Sys(sv)
    rec.update(off=off, d=d, ecc=ecc, L=L, n=dc.n, m=len(dc.G), leaves=len(dc.leaves), base=base, build_peak=peak() - base, cells=[len(l.cells) for l in sv.lv],
               count_by_code=sv.bytes(), touched=dict(kept=touched(sv)))
    F, G, D0 = dc.F, dc.G, dc.D0
    S.norms(F, G)
    del S.aD, S.aB, S.aBT
    Es = ES[:]
    ES.clear()
    e_bytes = sum(e.data.nbytes + e.indices.nbytes + e.indptr.nbytes for e in Es)
    # the monitor's copies |D|, |B| are made inside the loop by norms(): counted in the loop's blocks
    measure('kept', S, F, G, base + e_bytes, parts(sv, S, dc))
    ref, H = run('kept', S, F, G, D0)
    U = sv.start(G)
    rr = F - S.K(U)
    rr = rr - S.BT @ S.pj(sv.treeT(rr))
    z = sv.cycle(rr)
    e = np.random.default_rng(3).standard_normal(rr.shape)
    nz = lambda a: float((np.linalg.norm(S.l.Dx(a - z), axis=0) / np.linalg.norm(S.l.Dx(z), axis=0)).max())
    rec['cycle_noise'] = nz(sv.cycle(rr * (1 + 2.2e-16 * e)))
    for tag, k in (('compact', {}), ('compact, plain transfers', dict(E=Es)), ('single patches', dict(E=Es, f32=True)), ('single patches, rows put back', dict(E=Es, f32=True, put=True))):
        c = Compact(sv, **k)
        rec['stat ' + tag] = c.stat
        rec['cycle_against_kept ' + tag] = nz(c.cycle(rr))
        rec['touched'][tag] = c.touched()
        rec['bytes ' + tag] = fmt(walk(c.parts()))
        print(tag, 'bytes %.3e' % rec['bytes ' + tag]['total'], 'cycle %.1e noise %.1e' % (rec['cycle_against_kept ' + tag], rec['cycle_noise']), flush=True)
        try:
            run(tag, CSys(c), F, G, D0, ref)
            U, H = lean_cg(c, F, G)
        except np.linalg.LinAlgError as err:                  # seen with single factors only: the block is no longer positive
            rec['failed ' + tag] = str(err)
            print('failed', tag, err, flush=True)
            continue
        E = H[-1]['E'] + D0
        rec['lean ' + tag] = dict(steps=count(H, 'whole'), run=len(H) - 1, floor=min(h['whole'] for h in H), rows=max(h['rows'] for h in H), drag=float(np.linalg.norm(0.5 * (E + E.T) - 0.5 * (ref + ref.T)) / np.linalg.norm(ref)))
        print('lean', tag, rec['lean ' + tag], flush=True)
        if tag in ('compact, plain transfers', 'single patches, rows put back'):
            nm = out + '.pkl'
            with open(nm, 'wb') as fh:
                pickle.dump((c, F, G), fh)
            rec['fresh ' + tag] = q = json.loads(subprocess.run([sys.executable, 'fresh.py', nm], check=True, capture_output=True, text=True).stdout.splitlines()[-1])
            os.remove(nm)
            print('fresh', tag, q, flush=True)
    rec['seconds'] = time.time() - t0
    json.dump(rec, open(out, 'w'), indent=0, default=lambda o: o.item())


if __name__ == '__main__':
    a = sys.argv
    if len(a) == 5:
        from geom import pose
        o, d = pose(int(a[1]))
        main([float(x) for x in o], [float(x) for x in d], float(a[2]), int(a[3]), a[4])
    else:
        main([float(x) for x in a[1:4]], [float(x) for x in a[4:7]], float(a[7]), int(a[8]), a[9])
