"""ref2.py POINT f scene ...: the same one-step readings by the other seat's fitted program (other elements, meshes, solver)"""
import sys, json, time, numpy as np, run, scn, scene9
point, f = sys.argv[1], float(sys.argv[2])
for n in sys.argv[3:]:
    d = json.load(open('sc/%s.json' % n)); B = d['bodies']; t0 = time.time(); sh = [np.array(b['rest']) for b in B]; q0 = [np.r_[b['pose']['c'], b['pose']['th']] for b in B]; S = dict(room=scn.rect(8, 6), rho=max(scene9.POINT[point], 1e-9), mu=1., shapes=sh, q0=q0, told=lambda t: np.zeros((len(B), 3)), pose=lambda t: q0); m = run.March(S, .05, order=1, f=f, geo=dict(hc=.0005)); r = m.step(commit=False); J = m.J[:, 1:]; i = 3*d['mover']; o = {k: (J[i:i+2, i:i+2]@np.array(v)).tolist() for k, v in d['dirs'].items()}; o['turn'] = [float(J[i+2, i+2])]; print(json.dumps(dict(who='ref2', scene=n, point=point, cell=1., k=dict(f=f), F=o, n=r['n'], sec=round(time.time()-t0), gib=0)), flush=True)
