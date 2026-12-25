"""python walk1.py POSE ECC L OUT: live bytes by part of the solver state in run3.py's own loop, process memory, and numbers read a step."""
import json
import runpy
import sys
import tracemalloc
import numpy as np
import scipy.sparse as sp
from walk import walk, rss, reset_peak, peak
import direct, mg, mot, sysb, twist  # what run3.py needs

p, ecc, L, out = sys.argv[1:5]


def go(pose, lev, h, m, e, ref):
    sys.argv = ['run3.py', pose, lev, '--h', h, '--m', m, '--ecc', e, '--do', 'none', '--ref', ref, '--out', out.replace('.json', '_first.json')]
    return runpy.run_path('run3.py', run_name='__main__')


g = go('0', '1', '2', '2', '3.9', '3')
del g
mg.HITS.clear()
base = rss()
reset_peak()
g = go(p, L, '1', '3', ecc, '30')
rec = dict(pose=int(p), ecc=float(ecc), L=int(L), n=g['Lf'].n, m=g['B'].shape[0], build_peak=peak() - base, steps=len(g['h']), whole=[float(np.max(x)) for x in [g['res']['ref_true']]])
M, S, Lf = g['M'], g['S'], g['Lf']
lv = M.lev
at = lambda k, q=lv: [getattr(l, k) for l in q if hasattr(l, k)]
parts = [('leaf roots', [lv[0].D, getattr(lv[0], 'Dt', None)]), ('leaf roots, index copy', getattr(lv[0], 'ix', None)), ('coarse roots', at('D', lv[1:]) + at('Dt', lv[1:])), ('coarse roots, index copy', at('ix', lv[1:])),
         ('monitor copies', [g['A_'], g['aBt'], g['Y'].aB if hasattr(g['Y'], 'aB') else None]), ('rows', at('G')), ('transfers', at('P')), ('transfers, transposed', at('Pt')), ('restoring maps', at('Tt')), ('restoring maps, root side', at('TE')), ('row maps', at('R')),
         ('last level map', [lv[-1].T0, lv[-1].TE0]), ('patch factors', at('pack')), ('patch lists', at('pl')), ('root side of the compression', at('C') + at('Ct')), ('graph and supports', [at(k) for k in ('adj', 'edge', 'Sp', 'Sr', 'byc', 'kids', 'starcells')]),
         ('level meshes', at('M')), ('levels, other', lv), ('solver and discretisation, other', M), ('leaf rows', [Lf.B, Lf.Bt]), ('discretisation, other', [S, Lf, g['Y']]), ('loop vectors kept', [g[k] for k in ('F', 'G', 'D0', 'Ug', 'Us', 'Ps')]), ('driver, other', {k: v for k, v in g.items() if k not in ('__builtins__',)})]
w = walk(parts)
W = {k: dict(arrays=v[0], other=v[1], count=v[2]) for k, v in w.items()}
W['total'] = sum(v[0] + v[1] for v in w.values())
rec.update(walk=W, kept_rss=rss() - base)
b = g['bcg']
reset_peak()
b(g['F'], g['Ug'], 3)
rec['loop_peak_rss'] = peak() - base
tracemalloc.start()
b(g['F'], g['Ug'], 3)
rec['loop_blocks'] = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
rec['walk_plus_blocks_over_peak'] = (W['total'] + rec['loop_blocks']) / rec['loop_peak_rss']
rec['walk_over_kept'] = W['total'] / rec['kept_rss']
o = dict(roots=0, rows=0, patch=0, transfers=0, restoring=0, row_maps=0)
for i, l in enumerate(lv):
    last = i == len(lv) - 1
    nz = np.diff(l.D.tocsc().indptr)
    o['patch'] += (2 if last else 4) * int(l.pack[2][-1])
    o['roots'] += (2 if last else 4) * int(nz[l.pack[1]].sum())
    if i == 0:
        o['roots'] += 4 * l.D.nnz                    # K U, K Z formed twice each side
        o['rows'] += l.G.nnz
    if last:
        o['restoring'] += int(l.T0.size)
        continue
    o['roots'] += 2 * l.D.nnz
    o['transfers'] += 3 * l.P.nnz
    o['restoring'] += 2 * l.Tt.nnz
    o['rows'] += l.G.nnz
    o['row_maps'] += l.R.nnz
o['total'] = sum(o.values())
rec['touched'] = o
rec['levels'] = [[int(l.M.K), int(l.M.nc), int(l.n), len(l.pl)] for l in lv]
print({k: ('%.3e' % v if isinstance(v, (int, float)) else '') for k, v in rec.items() if k not in ('walk', 'touched')}, o)
for k, v in sorted(W.items(), key=lambda q: -(q[1]['arrays'] if isinstance(q[1], dict) else 0)):
    print('%-32s' % k, v)
json.dump(rec, open(out, 'w'), indent=0, default=lambda o: o.item())
