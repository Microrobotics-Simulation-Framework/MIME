"""ga2run.py march SCENE dt | one SCENE: R9GA2's frozen form on a judge's scenes of two discs"""
import sys, json, os, time, numpy as np, form
k, n = sys.argv[1:3]; d = json.load(open('sc/%s.json' % n)); os.makedirs('out', exist_ok=True); t0 = time.time()
def ramp(t, tr=.25): z = min(max(t/tr, 0.), 1.); return (tr*(z**3-z**4/2) if t < tr else tr/2+t-tr), z*z*(3-2*z)
if k == 'march':
    dt = float(sys.argv[3]); q0, V = np.array(d['q0'], float), np.array(d['V'], float); O = form.march([b['R'] for b in d['bodies']], lambda t: [tuple(v) for v in q0+ramp(t)[0]*V], lambda t: [tuple(v) for v in ramp(t)[1]*V], d['rho'], dt, int(round(d['T']/dt)), **({'box': tuple(map(float, d['room']))} if 'box' in form.march.__code__.co_varnames else {})); R = []
    for r in O: r = [np.asarray(v).tolist() for v in (r.values() if isinstance(r, dict) else r)]; R.append(r)
    json.dump(R, open('out/ga2-%s-%g.json' % (n, dt), 'w')); print(n, dt, R[-1], round(time.time()-t0), 's', flush=True)
else:
    B = d['bodies']; rad = [float(np.hypot(*b['rest'][0])) for b in B]; C = [(*b['pose']['c'], 0.) for b in B]
    for p, rho in (('REST', 0.), ('FLAGSHIP', 100.), ('HARD', 1000.)): J = np.array(form.one_step(rad, C, rho/.05)); i = 3*d['mover']; F = {w: (J[i:i+2, i:i+2]@np.array(v)).tolist() for w, v in d['dirs'].items()}; F['turn'] = [float(J[i+2, i+2])]; print(json.dumps(dict(who='ga2', scene=n, point=p, cell=1, k={}, F=F, sec=round(time.time()-t0), gib=0)), flush=True)
