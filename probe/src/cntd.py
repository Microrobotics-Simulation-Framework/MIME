"""python cntd.py OUT SCENE q,b ...: leaves asked for, counted only"""
import json, sys, numpy as np, cases, rule3 as R
org, o = np.array([-8.] * 3), []
b, cav = cases.get(sys.argv[2])
P = [x.parts[0] for x in b]
for a in sys.argv[3:]:
    q, bt, *e = map(float, a.split(','))
    S = R.place(R.Rule(P, cav, 6.4 / q, 2 / q, 8 / q, bt, edge=e[0] if e else 1.), cav, org, 1., 16)
    o.append(dict(scene=sys.argv[2], q=q, b=bt, edge=e, leaves=sum(int(R.wet(C, k, P, cav, org, 1.).sum()) for k, C in enumerate(R.leaves(S, 16))), levels=len(S)))
    print(o[-1], flush=True)
    json.dump(o, open(sys.argv[1], 'w'))
