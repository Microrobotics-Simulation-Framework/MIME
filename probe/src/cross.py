"""cross.py CASE OUT: the second code, unchanged, at a pose given in xcases.json: integers, smallest piece, direct solve, loop."""
import json, math, sys, time, resource, traceback
import numpy as np
from geom import Rig
from disc import Disc
from levels import Solver
from loop import Sys, block_cg, count, direct
from run import write

case, out = sys.argv[1], sys.argv[2]
c = json.load(open('xcases.json'))[case]
h, L, m = 1.0, 3, 3.0
t0 = time.time()
rig = Rig(c['off'], c['d'], c['ecc'], h, L, m)
dc = Disc(rig)
dc.assemble()
lv = dc.leaves
rel = np.array([l.vol / l.h**3 for l in lv])
o = np.argsort(rel)[:3]
i = int(o[0])
vol = float(sum(l.vol for l in lv))
rec = dict(case=case, off=c['off'], d=c['d'], ecc=c['ecc'], h=h, L=L, m=m, unknowns=dc.n, rows=4 * len(lv), pieces=len(lv), pieces_by_level=[sum(l.k == k for l in lv) for k in range(L + 1)],
           joined_pairs=len(dc.edges), cells_without_points=dc.drywet, smallest=[dict(share=float(rel[j]), level=lv[j].k, cell=list(map(int, lv[j].I))) for j in o], volume_relative_error=vol / (4 / 3 * math.pi * 316) - 1)
print({k: rec[k] for k in ('unknowns', 'rows', 'pieces_by_level', 'smallest')}, flush=True)
write(rec, out)
rs = []
try:
    sv = Solver(dc, lambda *a: None)
    S = Sys(sv)
except Exception as e:                                          # the direct solve needs level 0 only
    rec['solver_failed'] = traceback.format_exc()[-400:]
    from levels import leaf_level
    class _:
        pass
    sv = _()
    sv.dc, sv.lv = dc, [leaf_level(dc)]
    S = Sys(sv)
F, G, D0 = dc.F, dc.G, dc.D0
sym = lambda M: 0.5 * (M + M.T)
gn = np.linalg.norm(G, axis=0)


def Er(U):
    DU = S.l.Dx(U)
    a = F.T @ U
    return D0 - a - a.T + DU.T @ DU


def rowmiss(U):
    """miss of the rows: over the load's rows (worst column); over each row's own terms (worst row; worst of the smallest piece's four)"""
    g = abs(S.pj(S.B @ U) - G)
    t = g / np.maximum(abs(S.B) @ abs(U) + abs(G), 1e-300)
    return dict(over_load=float((np.linalg.norm(g, axis=0) / gn).max()), over_own_terms=float(t.max()), smallest_piece=float(t[4 * i:4 * i + 4].max()), worst_piece=int(t.max(1).argmax() // 4))


rec['smallest_piece_rows'] = dict(size=np.abs(S.B[4 * i:4 * i + 4]).max(1).toarray().ravel().tolist(), load=np.abs(G[4 * i:4 * i + 4]).max(1).tolist())
try:
    Ud, pd, info = direct(S, F, G, lambda *a: None)
    Ds = sym(Er(Ud))
    nD = float(np.linalg.norm(Ds))
    rec.update(direct=info, drag_direct=Ds.tolist(), size=nD, direct_rows=rowmiss(Ud), direct_reaction_against_energy=float(np.linalg.norm(D0 - F.T @ Ud - G.T @ pd - Ds)) / nD)
    print('direct', info['residual'], rec['direct_rows'], rec['direct_reaction_against_energy'], flush=True)
except Exception:
    rec['direct_failed'] = traceback.format_exc()[-400:]
    Ds = None
write(rec, out)
if 'solver_failed' not in rec:
    rec['merges'] = [{k: s.get(k) for k in ('K', 'merged', 'multi_set', 'short', 'short_rows', 'cut', 'cutmax', 'least_row_sv', 'most_restoring', 'least_row_cell')} for s in sv.stats if 'to' in s]
    try:
        U, p, H = block_cg(S, F, G)
        rec.update(steps_whole=count(H, 'whole'), steps_scaled=count(H, 'scaled'), steps_run=len(H) - 1, history=[dict(whole=x['whole'], scaled=x['scaled'], rows=x['rows']) for x in H],
                   floor=min(x['whole'] for x in H), rows_start=H[0]['rows'], rows_worst=max(x['rows'] for x in H), loop_rows=rowmiss(U), start_rows=rowmiss(H[0]['U']), drag_loop=(D0 + H[-1]['E']).tolist())
        if Ds is not None:
            rec['loop_against_direct'] = float(np.linalg.norm(sym(D0 + H[-1]['E']) - Ds)) / nD
            rec['energy_error_steps'] = [float((np.linalg.norm(S.l.Dx(x['U'] - Ud), axis=0) / np.linalg.norm(S.l.Dx(Ud), axis=0)).max()) for x in H]
    except Exception:
        rec['loop_failed'] = traceback.format_exc()[-400:]
rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
write(rec, out)
print({k: rec.get(k) for k in ('solver_failed', 'loop_failed', 'steps_whole', 'steps_scaled', 'steps_run', 'floor', 'rows_start', 'rows_worst', 'loop_against_direct', 'seconds', 'peak_bytes')})
