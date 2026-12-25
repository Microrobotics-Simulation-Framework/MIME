"""ref3.py ID [p:rule ...]: the resistance matrix of one pose of poses.json by the boundary integral (bi.py unchanged), at several resolutions; out/ref_ID.json."""
import json, math, os, resource, sys, time
import numpy as np
from bi import BI, ball, capsule, box, near


def walls(c, cg, rep=False):
    W, bod = [], []
    for i, b in enumerate(c['bodies']):
        p, = b['parts']                                           # one part a body: a union is not covered here
        if p['kind'] == 'ellipsoid':
            W.append(ball(i, np.array(p['c']), p['axes'], np.array(p['R']), 1))
            s = sorted(p['axes'])
            W[-1].scale = s[0]**2 / s[-1]
        elif p['kind'] == 'capsule':
            u, v = np.array(p['p']), np.array(p['q'])
            W.append(capsule(i, u, v, p['r'], 1, max(1, math.ceil(np.linalg.norm(v - u) / p['r'] / 3.5))))
        else:
            W.append(box(i, np.array(p['c']), p['half'], np.array(p['R']), 2))
        bod.append((np.array(b['centre']), b['length']))
    W.append(ball(-1, np.array(c['cavity']['c']), c['cavity']['r'], n=1))
    if not rep:
        return near(W, cg), bod
    k = 0                                                         # the clouds of points that measure the gap follow the refined patches
    while k != sum(len(w.kd) for w in W):
        k = sum(len(w.kd) for w in W)
        near(W, cg)
    return W, bod


i, res = sys.argv[1], sys.argv[2:] or ['4:2', '6:2']
rep = 'rep' in res                                                # near() repeated until no patch changes
res = [q for q in res if q != 'rep']
os.makedirs('out', exist_ok=True)
c, recs = json.load(open('poses_x.json' if '_' in i else 'poses.json'))[i], []
for q in res:
    t = time.time()
    p, cg = int(q.split(':')[0]), float(q.split(':')[1])
    q += 'r' if rep else ''
    try:
        W, bod = walls(c, cg, rep)
        N = 3 * p * p * sum(len(w.kd) for w in W)
        if N > 31000:
            recs.append(dict(res=q, n=N, skipped=True))
            print(i, q, 'too large', N, flush=True)
            continue
        B = BI(W, bod, p)
        recs.append(dict(res=q, n=N, patches=[len(w.kd) for w in W], asym=float(B.asym), R=B.R.tolist()))
        del B
    except Exception as x:
        recs.append(dict(res=q, failed=repr(x)))
    print(i, q, 'n', recs[-1].get('n'), 'asym', recs[-1].get('asym'), recs[-1].get('failed', ''), '%.0f s' % (time.time() - t), flush=True)
    json.dump(dict(case=i, runs=recs, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024), open('out/ref_%s%s.json' % (i, '_rep' if rep else ''), 'w'))
