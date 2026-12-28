"""Fine reference: where stuff stood before. The slow flow is solved anew on a fitted mesh at every moment (no in-between flow), points are followed back by the 4-stage rule.
python sref.py OUT.npz scene=close seed=1 m=1 h=.4 p=4 eps=.02     m: fineness of time"""
import sys, time, json, numpy as np, cs, fem
import ngsolve as ng
from fem import Flow, within, poly
ng.ngsglobals.msg_level = 0
a = dict(scene='close', seed='568651', m='1', h='.4', p='4', eps='.02', low='1e-3')
def main(out):
    m = float(a['m']); sc = cs.scene(a['scene'], a['seed']); low = float(a['low']); t0 = time.time(); keep = {}; n = [0]
    def flow(s, way):
        k = (round(s, 12), way)
        if k in keep: return keep[k]
        q = sc['at'](s); e = 1e-7*way; V = (sc['at'](s+e)-q)/e; P = cs.polys(sc, q); f = Flow(dict(room=('poly', sc['room'].tolist()), bodies=[dict(shapes=[('poly', p.tolist())], c=tuple(z[:2])) for p, z in zip(P[1:], q)]), p=int(a['p']), h=float(a['h']), eps=float(a['eps'])); u = f.solve(V.ravel()); n[0] += 1; keep[k] = lambda X: f.at([u], X, [V])[0]
        if len(keep) > 3: del keep[next(iter(keep))]
        return keep[k]
    def grid(s1, s0):
        """moments from s1 down to s0 within one half"""
        g1, g0 = sc['gap'](s1), sc['gap'](s0)
        if sc['kind'] in ('pass', 'spin'): k = max(int(np.ceil(60*m*(s1-s0))), 1); return np.linspace(s1, s0, k+1)
        k = max(int(np.ceil(abs(np.log(g0/g1))/.06*m)), 1); g = g1*(g0/g1)**(np.arange(k+1)/k); z = s1+(s0-s1)*(g-g1)/(g0-g1); z[0], z[-1] = s1, s0; return z
    def back(X, s1, s0):
        z = grid(s1, s0)
        for i, (t, s) in enumerate(zip(z[:-1], z[1:])):
            h = t-s; U, M, L = flow(t, -1), flow(.5*(t+s), -1), flow(s, 1); k1 = U(X); k2 = M(X-h/2*k1); k3 = M(X-h/2*k2); k4 = L(X-h*k3); X = X-h/6*(k1+2*k2+2*k3+k4)
            if i % 20 == 0: print(a['scene'], '%.4f' % s, 'solves', n[0], 'lost points', int((~np.isfinite(X)).any(1).sum()), round(time.time()-t0), 's', flush=True)
        return X
    d = low/(sc['info']['g0']) if a['scene'] == 'touch' else 0.; o = {}
    def half(X, s1, tag):
        X = back(X, s1, 1+d); o[tag+'_1'] = X; return back(X, 1-d, 0.)
    X, w, g = cs.marks(sc, 2.); o.update(end=X, end_w=w, end_g=g); o['end_0'] = half(X, 2., 'end')
    if a['scene'] != 'touch': X, w, g = cs.marks(sc, 1.); o.update(mid=X, mid_w=w, mid_g=g); o['mid_0'] = back(X, 1., 0.)
    for tag in ('end', 'mid'):
        if tag not in o: continue
        s = 2. if tag == 'end' else 1.; P = cs.polys(sc, sc['at'](s)); X = o[tag]; ok = np.all([(within(poly(p.tolist()), X) > .5) == (i == 0) for i, p in enumerate(P)], 0); F = o[tag+'_0']; Q = cs.polys(sc, sc['at'](0.)); bad = ~np.all([(within(poly(p.tolist()), F) > .5) == (i == 0) for i, p in enumerate(Q)], 0)&ok; o[tag+'_ok'] = ok; w = o[tag+'_w']; S = cs.marks(sc, 0.); okS = np.all([(within(poly(p.tolist()), S[0]) > .5) == (i == 0) for i, p in enumerate(Q)], 0); print(tag, 'fluid points', ok.sum(), 'area', w[ok].sum(), 'feet in a body', bad.sum(), {k: '%.2e' % ((w*ok)@f(F)/((S[1]*okS)@f(S[0]))-1) for k, f in sc['start'].items()}, flush=True)
    np.savez_compressed(out, **{k: v.astype(np.float32) if v.dtype == float else v for k, v in o.items()}, args=json.dumps(a), solves=n[0], sec=time.time()-t0)
if __name__ == '__main__': a.update(z.split('=') for z in sys.argv[2:]); main(sys.argv[1])
