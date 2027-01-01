"""The ripple: one step from rest (or a short march) of the same scene, the room's planes moved by parts of a cell, or the ball's grid turned otherwise. Nothing physical changes.
python lies.py '{scene..., "lies":[{"kshift":[.25,0,0]},...]}' out.json"""
import sys, json, io, contextlib, numpy as np, m3
p = json.loads(sys.argv[1]); L = p.pop('lies'); res = []
for l in L:
    f = io.StringIO()
    with contextlib.redirect_stdout(f): r = m3.run({**p, **l})
    F = [o['F'] for o in r]; res.append(dict(lie=l, F=F)); print(json.dumps(l), ' '.join('%.3f' % q for q in F[-1]), flush=True); json.dump(dict(p, res=res), open(sys.argv[2], 'w'))
A = np.array([r['F'][-1] for r in res]); s = np.abs(A).max(); print('mean', A.mean(0)); print('spread, % of the largest force: rms', np.round(100 * A.std(0) / s, 4), 'largest off the mean', np.round(100 * abs(A - A.mean(0)).max(0) / s, 4))
