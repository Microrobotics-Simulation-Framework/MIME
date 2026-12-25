"""film between a moving and a fixed box, gap g.  args: seed0 seed1"""
import sys, json, numpy as np
from bx import *
GAP = (1., .3, .1, .03, .01, .003, .001)
def pair(seed, g):
    r = np.random.default_rng(500 + seed); th = 0. if seed % 4 == 0 else r.choice([-1, 1]) * 10 ** r.uniform(-3, -1.1)
    La, Lb = r.uniform(1.6, 2.3), r.uniform(2.2, 3.); x = 4 + r.uniform(-.3, .3); f = r.uniform(.15, .85)      # the line y = 4 lies at the share f of the gap
    lift = r.uniform(-.5, .5) if seed % 3 == 2 else 0.                                                         # one in three: film off the line
    A = np.array([[-La / 2, 0], [La / 2, 0], [La / 2, 1.3], [-La / 2, 1.3]]); B = np.array([[-Lb / 2, -1.3], [Lb / 2, -1.3], [Lb / 2, 0], [-Lb / 2, 0]])
    A[:, 1] += f * g; B[:, 1] -= (1 - f) * g; c, s = np.cos(th), np.sin(th); R = np.array([[c, s], [-s, c]])
    return A @ R + [x, 4 + lift], B @ R + [x, 4 + lift], th, La, lift
if __name__ == '__main__':
    a0, a1 = int(sys.argv[1]), int(sys.argv[2]); out = open('film_%d.jsonl' % a0, 'w')
    for seed in range(a0, a1):
        for g in GAP:
            A, B, th, La, lift = pair(seed, g); rec = dict(seed=seed, g=g, th=th, La=La, lift=lift)
            t = np.array([np.cos(th), np.sin(th)]); n = np.array([-t[1], t[0]])
            for form in ('none', 'two', 'twov', 'twovP', 'twoL'):
                try:
                    m = Model(8, [Body(A), Body(B)], form=form); Fn = float(m.solve(n) @ n); r1 = m.res; Ft = float(m.solve(t) @ t); e = float(m.mineig()); q, blk = m.infsup()
                    rec[form] = dict(sq=Fn, sl=Ft, eig=e, inf=[float(z) for z in q], blk=float(min(blk)), res=max(r1, m.res), ndof=m.ndof)
                except Exception as err: rec[form] = dict(err=str(err)[:80])
            rec['law'] = [La ** 3 / g ** 3, La / g]; out.write(json.dumps(rec) + '\n'); out.flush()
