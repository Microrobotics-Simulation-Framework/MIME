"""flw.py H OUT "NAME POINT DT STEPS" ...: my own checks on build 1's flow (it sees only Sim.flow): slip, flux through loops, jumps of speed, loss by my own points against the form's own"""
import sys, json, time, numpy as np, march as mc, attack as at
H = float(sys.argv[1]); D = json.load(open('fresh.json')); O = []
for a in sys.argv[3:]:
    n, P, dt, k = a.split(); d = D[n]; w = time.time(); dt = float(dt); T = dt*int(k); o, S = mc.told(d, d['rho'][P], dt, H, 'plain', 2, T, P == 'HARD'); q = np.array(d['q0'])+mc.ramp(T)[0]*np.array(d['move']['V']); V = mc.ramp(T)[1]*np.array(d['move']['V']); u = lambda X: np.nan_to_num(S.flow(np.asarray(X)), nan=0.)
    r = dict(case=a, **at.flow(u, d['bodies'], q, V, d['room'])); x = S.x; r['loss_form'] = float(x@(S.end['Ko']@x)); r['holes'] = int(np.isnan(S.flow(np.random.default_rng(2).uniform(.01, 5.9, (4000, 2)))).sum()); print(r, flush=True)
    r['loss_mine'] = at.lossof(u, d['bodies'], q, d['room'], .05); r['sec'] = time.time()-w; print(r, flush=True); O.append(r); json.dump(O, open(sys.argv[2], 'w'))
