# mot.py: backward Euler through single events at a ladder of time steps. Usage: mot.py SEED MODE OUT KINDS NEV [NLADDER] [FORMS] [RUNGS]
import sys, json, time, numpy as np
from path import *
out, kinds, nev = sys.argv[3], sys.argv[4].split(','), int(sys.argv[5])
nlad = int(sys.argv[6]) if len(sys.argv) > 6 else 6
forms = [None if f == 'None' else f for f in sys.argv[7].split(',')] if len(sys.argv) > 7 else [None, 'bw', 'cell']
rungs = [int(v) for v in sys.argv[8].split(',')] if len(sys.argv) > 8 else list(range(nlad))
tt = np.array([e[0] for e in ev])
sel = []
for q, (te, kd, multi) in enumerate(ev):
    near = float(np.min(np.abs(np.delete(tt, q) - te))) if len(tt) > 1 else 1.0
    if any(k in kd for k in kinds) and near > 2e-3 and te > 0.12 and te < tmax - 0.12: sel.append((te, kd, near))
sel = sel[:nev]
fo = open(out, 'w')
fo.write(json.dumps(dict(head=1, seed=seed, mode=mode, nref=len(refine), nev=len(ev), sel=[(a_, b_, c_) for a_, b_, c_ in sel], allev=[(e[0], e[1]) for e in ev])) + '\n')
lad = [1.6e-2 / 4 ** i for i in rungs]
for te, kd, near in sel:
    for form in forms:
        for dl in lad:
            ts_ = te + (np.arange(14) - 6.5) * dl
            m = Model(N, bodies(ts_[0]), refine=refine, form=form, mv=MV, ng=NG)
            o = m.solve(U=U)
            R = [float(np.dot(o['R'], U))]; KE = [o['KE']]; bal = [0.0]; du2 = [0.0]; ds = [o['diss']]; nn = [o['n']]
            for k in range(1, 14):
                m2 = Model(N, bodies(ts_[k]), refine=refine, form=form, mv=MV, old=m, ng=NG)
                m.old = None
                o = m2.solve(U=U, dt=dl)
                Rk = float(np.dot(o['R'], U))
                # identity: KE_new - KE_old(on the new fluid) + du2/2 + dt diss = dt U.R
                bal.append(float(o['KE'] - 0.5 * m2.uo2 + 0.5 * m2.du2 + dl * o['diss'] - dl * Rk))
                R.append(Rk); KE.append(o['KE']); du2.append(m2.du2); ds.append(o['diss']); nn.append(o['n'])
                m = m2
            fo.write(json.dumps(dict(t=te, kind=kd, near=near, form=str(form), dl=dl, R=R, KE=KE, bal=bal, du2=du2, diss=ds, n=nn)) + '\n'); fo.flush()
fo.write(json.dumps(dict(done=1, secs=time.time() - t0)) + '\n')
