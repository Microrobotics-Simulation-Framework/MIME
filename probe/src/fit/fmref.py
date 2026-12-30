"""fmref.py SCENE OUT key=value (as run.py): R9REF's rebuilt fitted mesh on a judge's scene of several told bodies"""
import sys, json, math, numpy as np, scn, run
d = json.load(open('sc/%s.json' % sys.argv[1])); kw = dict(z.split('=') for z in sys.argv[3:]); st = float(kw.pop('side', .012))
if 'rest' in d: P = np.array(d['rest']); d['bodies'] = [dict(box=np.ptp(P, 0).tolist()) if len(P) == 4 else dict(R=float(np.hypot(*P[0])))]; d['q0'], d['V'], d['T'], d['rho'] = [d['q0']], [d['V']], .7, 100 
q0, V = np.array(d['q0'], float), np.array(d['V'], float); sh = []
for i, b in enumerate(d['bodies']):
    if 'R' in b: R = b['R']; sh.append(scn.disc(R, max(60, int(2*math.pi*R/st))))
    else: sh.append(scn.box(*b['box']))
S = dict(room=scn.rect(*d['room']), rho=float(kw.pop('rho', d['rho'])), mu=1., T=d['T'], shapes=sh, q0=[q for q in q0], told=lambda t: V*scn.ramp(t)[1], pose=lambda t: q0+V*scn.ramp(t)[0]); scn.scene = lambda n, k: S; run.main(sys.argv[2], dict(kw, scene='mine'))
