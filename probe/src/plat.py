"""force level (mass part) against the thickness e of a strip that dies or is born.  args: seed forms sig nu e-list"""
import sys, json
from mot import *
seed, forms, sig, nu = int(sys.argv[1]), sys.argv[2].split(','), float(sys.argv[3]), float(sys.argv[4]); E = [float(z) for z in sys.argv[5].split(',')]
kind = sys.argv[6] if len(sys.argv) > 6 else 'aligned'; k = int(sys.argv[7]) if len(sys.argv) > 7 else 1
V, d = case(kind, seed); V = np.asarray(V, np.longdouble); d = d / np.linalg.norm(d); U = d
out = open('plat_%s_%d_%d_%g_%g.jsonl' % (kind, seed, k, sig, nu), 'w')
for form in forms:
    r = []
    for e in E:
        o = None
        for n in range(-4, 1):
            m = Model(N * k, [Body(V * k, d * (e + n * sig), U)], form=form, nu=nu, dt=sig if o else None, old=o); m.solve(U)
            if o is None: f0 = float(m.Fv @ U)
            o = m
        r.append(float(m.Fv @ U) - f0)
    out.write(json.dumps(dict(kind=kind, seed=seed, k=k, sig=sig, nu=nu, form=form, e=E, dF=r, F0=f0)) + '\n'); out.flush()
    print(kind, seed, form, 'F0 %.3f' % f0, ' '.join('%g:%.3f' % z for z in zip(E, r)), flush=True)
