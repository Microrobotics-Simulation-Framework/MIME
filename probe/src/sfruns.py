"""python sfruns.py OUT case=spin body=soft|rigid m=100 rho=10 rb=1 dt=.1 T=.6 h=1"""
import sys, json, math, importlib, numpy as np, laws as W
form = [z[5:] for z in sys.argv if z.startswith('form=')] or ['sf']; M = importlib.import_module(form[0]+'march')
a = dict(form='sf', nq='8', push='600', case='spin', body='soft', m='100', rho='10', rb='1', dt='.1', T='.6', h='1', half='.6,.3', ns='.2', mu='1', its='10', e='1', r='1', share='.25', move='0', tol='1e-5')
def rect(hx, hy, ns, c, th):
    P = []; C = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    for p, q in zip(C, C[1:]+C[:1]): k = max(1, round(math.dist(p, q)/ns)); P += [(p[0]+(q[0]-p[0])*i/k, p[1]+(q[1]-p[1])*i/k) for i in range(k)]
    R = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]]); return np.array(P)@R+c
def main(out, kw):
    a.update(kw); f = {k: float(v) for k, v in a.items() if k not in ('case', 'body', 'half', 'form')}; M.OPT['nq'] = int(f['nq']); c = np.array([2.2, 1.9] if a['case'] != 'sheet' else [2.2, .15]); hx, hy = map(float, a['half'].split(',')); P = rect(hx, hy, f['ns'], c, .3 if a['case'] != 'sheet' else 0.); rho, rb = f['rho'], f['rb']*f['rho']; sp = [W.Speed(rb)]; ar = 4*hx*hy
    L = sp if a['body'] == 'rigid' else sp+[W.Rub(f['mu']), W.Spring(f['m'], f['e'])] if a['body'] == 'soft' else sp+[W.Rub(f['mu']), W.Melt(f['m'], f['r'], e=f['e'])]
    if a['case'] == 'spin': V = (.4, 0., 3.); u = lambda X: np.stack([V[0]-V[2]*(X-c)[:, 1], V[1]+V[2]*(X-c)[:, 0]], 1)*M.lb.inpoly(X, P)[:, None]
    else: u = lambda X: 0*X; L = L+[W.Push(lambda X, t: np.repeat([[40., 10.]], len(X), 0) if a['case'] != 'sheet' else np.stack([0*X[:, 0], f['push']*np.cos(4*(X[:, 0]-2.2))], 1))]          # pushed from rest
    w = M.World([[0, 0], [5, 0], [5, 4], [0, 4]], [W.Speed(rho), W.Rub(1.)], [dict(poly=P, laws=L, rigid=a['body'] == 'rigid')], f['h']); w.begin(u, f['dt']); rows = []
    for i in range(int(round(f['T']/f['dt']))):
        r = w.step(f['dt'], f['share'], its=int(f['its']), tol=f['tol']); m = w.motion(0); r.update(t=w.t, c=m[0], v=m[1], w=m[2], area=M.lb.area(w.out[0])/ar-1, out=w.out[0].tolist()); rows.append(r); print('%.3f c %.5f %.5f w %.5f kin %.5f spring %.5f sloss %.4f false %+.1e lost %.4f work %.4f rub %.4f area %+.1e bal %+.1e one %.2f it %d ch %.0e n %d out %d %.0e %ds' % (r['t'], *r['c'], r['w'], r['kin'], r['spring'], r['springloss'], r['false'], r['lost'], r['work'], r['rub'], r['area'], r['bal'] or 0., r['one'], r['it'], r['ch'], r['n'], r.get('stray', 0), r.get('far', 0.), r['sec']), flush=True); json.dump(dict(args=a, rows=rows), open(out, 'w'))
if __name__ == '__main__': main(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))
