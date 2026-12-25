"""short windows about an exact event in motion.  args: kind seed0 seed1 Re forms k"""
import sys, json, numpy as np, time
from ev import *
SIG = (3e-2, 5e-3, 1e-3, 2e-4, 3e-5)
def run(V, d, form, sig, nu, k=1, nb=8, na=8, th=.37):
    U = d; m = Model(N * k, [Body(V * k, d * (-nb - th) * sig, U)], form=form, nu=nu); m.solve(U); out = [float(m.Fv @ U)]; res = 0
    for n in range(-nb + 1, na + 1):
        m = Model(N * k, [Body(V * k, d * (n - th) * sig, U)], form=form, nu=nu, dt=sig, old=m); m.solve(U); out.append(float(m.Fv @ U)); res = max(res, m.res)
    return out, res
if __name__ == '__main__':
    kind, a0, a1, Re, forms = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5].split(',')
    out = open('mot_%s_%d_%g.jsonl' % (kind, a0, Re), 'w')
    for seed in range(a0, a1):
        V, d = case(kind, seed); V = np.asarray(V, np.longdouble); d = d / np.linalg.norm(d)
        if seed % 2: d = -d
        for form in forms:
            for sig in SIG:
                t = time.time(); f, res = run(V, d, form, sig, 1 / Re)
                out.write(json.dumps(dict(kind=kind, seed=seed, Re=Re, form=form, sig=sig, F=f, res=res, nb=8, t=time.time() - t)) + '\n'); out.flush()
