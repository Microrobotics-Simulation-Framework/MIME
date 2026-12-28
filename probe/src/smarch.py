"""python smarch.py MARCHER CASE out.json dt=.05 T=1.5 h=1 ns=.15 nq=8 its=6 tol=1e-4 hours=2.5   a soft body that keeps its stretch, pushed in dense fluid (cases of the moving-mesh reference: blocksoft blockstiff barsoft barstiff), share e = 1/4"""
import sys, json, time, math, importlib, numpy as np, laws as W
CASE = dict(blocksoft=((2.6, 2.1), (.7, .45), 300.), blockstiff=((2.6, 2.1), (.7, .45), 3e3), barsoft=((3.1, 1.9), (1.2, .15), 3e3), barstiff=((3.1, 1.9), (1.2, .15), 3e4))
class Load(W.Push):
    """push known at the matter's own first places"""
    def __init__(s, c, bar): s.c, s.bar = np.array(c), bar
    def start(s, X, u): s.X = X-s.c; return {}
    def fun(s, X, t):
        g = math.sin(math.pi*t/.6)**2 if 0 < t < .6 else 0.; x, y = s.X.T; return g*(np.stack([0*x, -600*np.cos(math.pi*x/1.2)+30], 1) if s.bar else np.stack([220+330*y, 40+60*x], 1))
def rect(c, h, ns):
    P, at = [], []; C = [(-h[0], -h[1]), (h[0], -h[1]), (h[0], h[1]), (-h[0], h[1])]
    for p, q in zip(C, C[1:]+C[:1]): at.append(len(P)); k = max(1, round(math.dist(p, q)/ns)); P += [(p[0]+(q[0]-p[0])*i/k, p[1]+(q[1]-p[1])*i/k) for i in range(k)]
    return np.array(P)+c, at
def main(m, case, out, kw):
    a = dict(dt=.05, T=1.5, h=1., ns=.15, nq=8, its=6, tol=1e-4, hours=2.5, share=.25); a.update({k: float(v) for k, v in kw.items()}); M = importlib.import_module(m); M.OPT['nq'] = int(a['nq']); c, h, G = CASE[case]; P, at = rect(c, h, a['ns']); L = [W.Speed(100.), W.Spring(G, 1.), Load(c, case[:3] == 'bar')]; w = M.World([[0, 0], [6, 0], [6, 4], [0, 4]], [W.Speed(100.), W.Rub(1.)], [dict(poly=P, laws=L)], a['h']); w.begin(lambda X: 0*X, a['dt']); rows = []; t0 = time.time(); ar = 4*h[0]*h[1]
    for i in range(int(round(a['T']/a['dt']))):
        r = w.step(a['dt'], a['share'], its=int(a['its']), tol=a['tol']); q = w.motion(0); r.update(t=w.t, c=q[0], v=q[1], w=q[2], area=M.lb.area(w.out[0])/ar-1, corners=w.out[0][at].tolist()); rows.append({k: v for k, v in r.items() if k != 'F'}); json.dump(dict(m=m, case=case, args=a, rows=rows), open(out, 'w'))
        print('%.3f c %.5f %.5f v %.5f %.5f spring %.4f kin %.4f work %.4f area %.1e bal %.1e it %d ch %.0e n %d out %d %.0e %ds' % (r['t'], *r['c'], *r['v'], r['spring'], r['kin'], r['work'], r['area'], r['bal'] or 0, r['it'], r['ch'], r['n'], r.get('stray', 0), r.get('far', 0.), r['sec']), flush=True)
        if time.time()-t0 > 3600*a['hours']: break
if __name__ == '__main__': main(sys.argv[1], sys.argv[2], sys.argv[3], dict(z.split('=') for z in sys.argv[4:]))
