"""flmrun.py march SCENE dt [H=] [POINT=rho] | one SCENE8 POINT [H=]: R9FLM's frozen form (multi.py) on a judge's scene; layouts by its go.py"""
import sys, json, os, time, resource, math, numpy as np, multi as m
from multi import Many, Disc, Box, march2, held
o = dict(v.split('=') for v in sys.argv[3:] if '=' in v); a = [v for v in sys.argv[3:] if '=' not in v]; d = json.load(open('sc/%s.json' % sys.argv[2])); os.makedirs('out', exist_ok=True); t0 = time.time()
PTS = {} if 'q' not in o else dict(gt=int(o['q']), gs=int(o['q']), gr=int(o['q'])+2); HC = float(o.get('hc', .003)); OWN = 'own' in o   # own=1: the builder's box layer (1.2 at cell .5, .8 at .25); own=2: also its corner points (KF 20, 8 x 8)
if OWN and o['own'] == '2': m.KF = 20; PTS = dict(gt=8, gs=8)
def ramp(t, tr=.25): z = min(max(t/tr, 0.), 1.); return (tr*(z**3-z**4/2) if t < tr else tr/2+t-tr), z*z*(3-2*z)
def make(L, H, bod, rho): lay = 3*H; B = min(2*H, lay); return Many(L, H, [Disc(b['R'], lay, B, H, h0=min(.015, .3*b['R']), g=.4, lev=H/.25) if 'R' in b else Box(tuple(b['box']), (1.2 if H > .3 else .8) if OWN else lay, B, H, h0=HC, g=.8, lev=H/.5) for b in bod], rho=rho, rb=0., **PTS)
def told(d):
    if 'rest' in d: P = np.array(d['rest']); return [dict(box=np.ptp(P, 0).tolist()) if len(P) == 4 else dict(R=float(np.hypot(*P[0])))], np.array([d['q0']]), np.array([d['V']])
    return d['bodies'], np.array(d['q0'], float), np.array(d['V'], float)
if sys.argv[1] == 'march':
    dt = float(a[0]); H = float(o.get('H', d.get('H', .5))); rho = float(o.get('rho', d.get('rho', 100))); bod, q0, V = told(d); s = make(tuple(d['room']), H, bod, rho); T = float(o.get('T', d.get('T', .7))); R = []
    def say(r): R.append({k: np.asarray(v).tolist() for k, v in r.items()}); json.dump(R, open('out/flm-%s-%g-%g-%g%s.json' % (d['name'], rho, dt, H, o.get('fault', '')+'own'+o['own'] if OWN else '' if not PTS and HC == .003 else 'q%shc%g' % (o.get('q', 6), HC)), 'w'))
    march2(s, dt, T, lambda t: q0+ramp(t)[0]*V, lambda t: ramp(t)[1]*V, say=say, fault=o.get('fault')); print(d['name'], rho, dt, H, 'F', np.round(R[-1]['F'], 2).tolist(), 'false', max(r['false'] for r in R), 'n', R[-1]['n'], 'pts', R[-1]['pts'], 'sec %.0f GB %.2f' % (time.time()-t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
else:                                              # one step from rest, a judge's two-body scene of the sheet's kind
    for pt, rho in (('REST', 0.), ('FLAGSHIP', 100.), ('HARD', 1000.)):
        for H in [float(h) for h in o.get('H', '.5/.25').split('/')]:
            bod, C = [], []
            for b in d['bodies']:
                P = np.array(b['rest']); c = b['pose']['c']; th = b['pose'].get('th', 0.)
                if len(P) == 4: e = P[1]-P[0]; bod.append(dict(box=[float(np.hypot(*e)), float(np.hypot(*(P[2]-P[1])))])); C.append([*c, th+math.atan2(e[1], e[0])])
                else: bod.append(dict(R=float(np.hypot(*P[0])))); C.append([*c, 0.])
            t1 = time.time(); s = make(tuple(d['room']), H, bod, 0.); J = held(s, np.array(C), rho/.05); i = 3*d['mover']; F = {k: (J[i:i+2, i:i+2]@np.array(v)).tolist() for k, v in d['dirs'].items()}; F['turn'] = [float(J[i+2, i+2])]; print(json.dumps(dict(who='flmown'+o['own'] if OWN else 'flm', scene=sys.argv[2], point=pt, cell=H, k={}, F=F, n=int(s.nun), pts=int(sum(s.npt)), sec=round(time.time()-t1), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2))), flush=True)
