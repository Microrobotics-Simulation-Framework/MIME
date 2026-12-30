"""Control: a long level bar (the plane scene's section .8 x .6, room 8 x 6) in rooms 12 and 16 long, ends 2 from the walls. Resistance grows by the plane's number for each unit of length once the ends are far.
python bar.py CELL key=val  -> resistances of both bars, the difference per length, and against the plane (judge's finest)"""
import sys, json, numpy as np, form3
from scene3 import Scene3
PL = np.linalg.inv(np.array([[4.23956723e-2, -4.83819620e-5, 1.66992743e-4], [-4.83819620e-5, 4.53788726e-2, -7.73232250e-6], [1.66992743e-4, -7.73232250e-6, 1.07103288e-2]]))
def scene(Ly):
    h = [.8, (Ly-4)/2, .6]; c = [4.15, Ly/2, 3.05]; v = 1/(8*h[0]*h[1]*h[2]); Z = np.zeros((3, 3)); T = Z.copy(); T[0, 2] = v; T[2, 0] = -v
    L = [dict(name=n, parts=[dict(on='body', f0=list(f), A=A.tolist(), c=c)]) for n, f, A in (('x', (v, 0, 0), Z), ('z', (0, 0, v), Z), ('t', (0, 0, 0), T))]
    return Scene3(dict(name='bar%g' % Ly, kind='box', room=[8., float(Ly), 6.], al=0., bodies=[dict(name='body', shape='box', ratio='rigid', c=c, rho=0., half=h, Q=np.eye(3).tolist())], loads=L))
if __name__ == '__main__':
    cell = float(sys.argv[1]); o = {k: float(v) for k, v in (a.split('=') for a in sys.argv[2:])}; R = []
    for Ly in (12, 16): r = form3.solve(scene(Ly), cell, **o); R.append(np.linalg.inv((r['P']+r['P'].T)/2)); print(Ly, r['n'], r['pts'], r['t_setup'], r['warn'], np.diag(R[-1]).tolist(), flush=True)
    D = (R[1]-R[0])/4; q = 100*(np.diag(D)/np.diag(PL)-1); json.dump(dict(cell=cell, plane=np.diag(PL).tolist(), space=np.diag(D).tolist(), off=q.tolist(), R=[np.diag(v).tolist() for v in R]), open('res.jsonl', 'a')); print('plane', np.diag(PL), 'space', np.diag(D), 'off %', q.round(2))
