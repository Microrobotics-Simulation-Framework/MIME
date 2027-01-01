"""inst.py OUT SCENE POINT DT times "keys;keys;...": one step from rest (the carried flow is exactly nought) that ends at the pose of each time, at the told speed: the force of that one step for each set of sizes"""
import sys, json, time, numpy as np
import grd, step as st
def force(d, rho, K, dt, hard, t):
    F, info = grd.build(d, rho, K, dt, hard); q0, V = np.array(d['q0'], float), np.array(d['move']['V'], float); pose = lambda s: q0+grd.ramp(s)[0]*V; rate = lambda s: grd.ramp(s)[1]*V; S = st.Sim(F, pose(t-dt), [True]*len(q0), int(K.get('passes', 2)))
    f, b = S.step(dt, pose(t), rate(t), lambda s: (pose(t-dt+s*dt).ravel(), rate(t-dt+s*dt).ravel())); return f.ravel().tolist(), F.n
out, sc, P, dt, T, L = sys.argv[1:7]; dt = float(dt); O = []
for k in L.split(';'):
    for t in T.split():
        d = json.load(open('open_scenes.json'))[sc]; w = time.time(); f, n = force(d, d['rho'][P], grd.keys(k.split()), dt, P == 'HARD', float(t)); O.append(dict(scene=sc, point=P, dt=dt, keys=k, t=float(t), F=f, n=n)); print('%-60s t %s n %d %.1fs %s' % (k, t, n, time.time()-w, np.array2string(np.array(f), precision=6, max_line_width=250)), flush=True)
json.dump(O, open('inst_%s.json' % out, 'w'))
