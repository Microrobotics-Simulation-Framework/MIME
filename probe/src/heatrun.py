"""Things kept without a stretch: python heatrun.py OUT case=both|plain|rigid|nan|hurt n=2 : a body in dense fluid, pushed; both store heat that spreads"""
import sys, json, time, importlib, numpy as np, laws as W, mine, path, carry as Ca
from runs import rect
a = dict(case='both', mod='march', n='2', dt='.05', its='4', m='300')
def main(out):
    M = importlib.import_module(a['mod']); n, dt, c = int(a['n']), float(a['dt']), (2.6, 2.1); P = rect(.7, .45, .2, np.array(c), 0.); push = W.Push(lambda X, t: np.stack([300+0*X[:, 0], 60+200*(X[:, 0]-c[0])], 1)); s = a['case']; ho = lambda X: np.exp(-((X-[2.0, 2.6])**2).sum(1)/.3); hb = lambda X: 1.*(X[:, 0] > c[0])
    H = [] if s == 'plain' else [W.Heat(.01, ho)]; Hb = [] if s == 'plain' else [W.Heat(.01, hb)]
    if s == 'nan': H = [W.Heat(.01, lambda X: np.where(X[:, 0] > 5.9, np.nan, 1.))]
    body = dict(both=lambda: [W.Speed(100.), W.Spring(float(a['m']), 1.), push], hurt=lambda: [W.Speed(100.), mine.Hurt(float(a['m']), .001, .1), push])
    B = dict(poly=P, laws=body.get(s, body['both'])()+Hb) if s != 'rigid' else dict(poly=P, laws=[W.Speed(100.)]+Hb, rigid=True, told=lambda t0, t1, om: np.array([1., .2, .5]))
    if s == 'hurt': B['laws'] = B['laws'][:-1]
    w = M.World([[0, 0], [6, 0], [6, 4], [0, 4]], [W.Speed(100.), W.Rub(1.)]+H, [B]); rows = []
    try:
        w.begin(lambda X: 0*X, dt)
        for i in range(n):
            r = w.step(dt, .25, its=int(a['its']), tol=3e-4); q = dict(t=w.t, vel=w.motion(0)[1], spring=r['spring'], bal=r['bal'], F=r['F'], it=r['it'], unsolved=Ca.middle.sum, worst=Ca.middle.worst, heat=[{k: [o['total']/o['start']-1, float(o['v'].min()), float(o['v'].max()), o['big']] for k, o in f.items()} for f in getattr(w, 'fun', [])], sec=r['sec']); rows.append(q); print(q, flush=True); json.dump(dict(args=a, rows=rows), open(out, 'w'))
    except path.Miss as e: print('STOPPED:', e); json.dump(dict(args=a, rows=rows, stop=str(e)), open(out, 'w'))
if __name__ == '__main__': a.update(z.split('=') for z in sys.argv[2:]); main(sys.argv[1])
