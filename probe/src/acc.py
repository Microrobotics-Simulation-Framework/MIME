"""drag of one body, random pose, lattices x1, x2, x4.  args: seed0 seed1"""
import sys, json, numpy as np
from ev import *
a0, a1 = int(sys.argv[1]), int(sys.argv[2]); out = open('acc_%d.jsonl' % a0, 'w')
for seed in range(a0, a1):
    r = np.random.default_rng(900 + seed)
    while True:
        m_ = [4, 4, 3, 16][seed % 4]; th = 0. if seed % 4 == 0 else r.uniform(0, 7); c = 4 + r.uniform(-.5, .5, 2)
        V = rect(c[0], c[1], *r.uniform(1.8, 2.9, 2), th) if m_ == 4 else ngon(c[0], c[1], 1.4, m_, th)
        if inside(V, N): break
    rec = dict(seed=seed, m=m_)
    for k, forms in ((1, ('none', 'two', 'twoP', 'twov', 'twovP', 'twoL')), (2, ('none', 'two', 'twov', 'twoL')), (4, ('none', 'two'))):
        for f in forms:
            v = []
            m = Model(N * k, [Body(V * k)], form=f)
            for U in ((1., 0.), (0., 1.)): v.append(float(m.solve(np.array(U)) @ U))
            rec['%s%d' % (f, k)] = v; rec['n%s%d' % (f, k)] = m.ndof
    out.write(json.dumps(rec) + '\n'); out.flush()
