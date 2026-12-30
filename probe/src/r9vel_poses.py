"""arm: python r9vel_poses.py BODY FORM LEVELS(1/H, commas) NPOSES SEED : inf-sup constants over random poses and near-coincident lines"""
import sys, time, json, resource; import numpy as np
from r9vel_core import *
B = {'disc': Disc, 'box': Box, 'tri': Tri}[sys.argv[1]]; form = sys.argv[2]; N = int(sys.argv[4]); rng = np.random.default_rng(int(sys.argv[5]))
u = rng.uniform(-.5, .5, (N, 2)); th = rng.uniform(0, np.pi/2, N); out = []
near = [(d, t, 0.) for t in (0., .3) for d in (.5, .1, .01, 1e-3, 1e-4)]+[(.01, .02, a) for a in (.01, 1e-3)]
nl = 4 if form.startswith('ADD') else 3; t0 = time.time()
for m in sys.argv[3].split(','):
    H = 1/int(m)
    for tag, poses in (('random', [(a, b, c) for (a, b), c in zip(u, th)]), ('near', near)):
        for k, (a, b, c) in enumerate(poses):
            body = B(H, nl, (a*H, b*H, c), 2); s = Scene(body, H, 7); T, P, kR = build(s, form)
            try: be, sz = infsup(s, T, P, kR, form.endswith('each'))
            except Exception as e: be, sz = np.full(6, np.nan), (0, 0); print('FAILED', repr(e)[:200])
            out.append(dict(H=H, set=tag, pose=[a, b, c], beta=be.tolist(), size=sz)); print(sys.argv[1], form, m, tag, k, np.round(be, 5), sz, round(time.time()-t0), flush=True)
        q = np.array([o['beta'] for o in out if o['H'] == H and o['set'] == tag])
        print('SUM', sys.argv[1], form, 'H=1/'+m, tag, 'lowest', np.nanmin(q[:, :3], 0).round(5), 'median', np.nanmedian(q[:, :3], 0).round(5), 'null', (q < 1e-4).sum(1).max(), flush=True)
json.dump(out, open('out_%s_%s_%s.json' % (sys.argv[1], form, sys.argv[3].replace(',', '_')), 'w'))
print('MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
