"""What one step costs, measured: python cost.py KIND al [mirror]. No reference; own reading at n + 1 points only."""
import sys, json, time, resource, numpy as np
import soft3 as s3, scene3 as sc
kind, al, mir = sys.argv[1], float(sys.argv[2]), eval(sys.argv[3])
room, half = dict(sheet10=((14, 14, 6), (5, 5, .025)), swimmer=((12, 6, 6), (4, .15, .05)), block=((8, 6, 6), (1, 1, 1)))[kind]; c = [room[0] / 2 - .13, room[1] / 2, 3.06]
b = sc.box('sheet', 100, c, half); L = sc.sheet_loads(b); L = {k: L[k] for k in ('push_x', 'push_z', 'spin_y', 'bend', 'twist')}; S = dict(name='sheet-cost-' + kind, room=list(map(float, room)), al=al, bodies=[b], loads=L, opens=[])
for n in (5, 6):
    t = time.time(); m = s3.Model(S, near='auto', lay=(1,), mirror=mir); m.build(n, 5); t1 = time.time(); m.solve(); t2 = time.time(); m.witness(n + 1, 6); E = 2 * m.al * m.K + m.D.sum(0); g = 100 * (np.diag(E) / np.diag(m.C) - 1); room_n = int((m.live < m.fam[0][1]).sum())
    row = dict(kind=kind, al=al, mirror=mir, n=n, N=m.N, room=room_n, points=m.npt, functions=round(m.nfun / m.npt), **m.tm, **m.ts, it=m.it, set_up=round(t1 - t, 1), solving=round(t2 - t1, 1), witness=np.round(g, 2).tolist(), C=np.diag(m.C).tolist(), mem=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)); print(json.dumps(row), flush=True); open('cost.jsonl', 'a').write(json.dumps(row) + '\n')
    if np.abs(g).max() < 1: break
