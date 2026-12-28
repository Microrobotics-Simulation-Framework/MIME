"""python t1.py K h WHAT ..: block that can be squeezed. K: number or 'const'. WHAT: a (sealed), b (open, growth), src (no source, fluid with stiffness K too), bare (control: no rest functions), split (control: patches of one family), st (steps only), sheet"""
import sys, json, time, numpy as np, mscene as ms, mref, mjudge, oldscene, core
from core import Field
from laws.viscosity import Viscosity
from laws.volume import Volume
from laws.given import Given
K = None if sys.argv[1] == 'const' else float(sys.argv[1]); h = float(sys.argv[2]); r3 = lambda a: [float('%.3g' % x) for x in np.ravel(a)]
def get(w):
    P = ms.drop(ms.bar(3, 0, 1.8, .05) if w == 'sheet' else ms.bar(3, 0, 1.6, .8, .35), .1); m = ms.mat(1., lam=K); sq = ms.mat(1., lam=1.); T = ms.rot(P, .3)+np.array([1.1, .7])
    sc = ms.scene('t1'+w, ms.PLAIN, [ms.swell(P, m) if w == 'b' else (P, m)], [1] if w in ('b', 'sheet') else (), noload=True); sc['loads'] = ms.loads(T, sq if w != 'b' or K else m, 0); return sc
def steps(a, sc):
    m = len(sc['loads']); H = a.sp.count(a.F[:, :m], a.Z[:, :m]); return {str(e): [next((i+1 for i, x in enumerate(w) if x < e), -1) for w in H] for e in (1e-4, 1e-5, 1e-6)}
for w in sys.argv[3:]:
    t = time.time(); d = dict(what=w, K=sys.argv[1], h=h); off = (.37*h, .21*h)
    if w == 'src':
        P = np.array(get('a')['bodies'][0]['poly']); sc = get('b'); o = core.solve(dict(room=sc['room'], ends=[1], polys=[P], laws=[[Viscosity(1.), Volume(K)], [Viscosity(1.), Volume(K), Given('volume rate', 1/ms.area(P))]], fields=[Field('v', 'flow', net='volume rate')]), h, off); X, q, n = o.sp.face(('side', 1), 0); d.update(outflow=float((o.value('v', X, 0)[-1]*n).sum(1)@q), N=o.sp.N)
        s = o.sp; H = s.count(o.F[:, -1:], o.Z[:, -1:]); d['steps'] = {str(e): [next((i+1 for i, x in enumerate(u) if x < e), -1) for u in H] for e in (1e-4, 1e-5, 1e-6)}; sd = get('b'); sd['bodies'][0]['mat']['lam'] = None; r = mref.Ref(sd, .3); X = ms.points(sd)[0]; A, B = o.value('v', X)[-1], r.flow(X)[-1]; d['flow_err_pct'] = r3(100*np.sqrt(((A-B)**2).sum()/(B**2).sum()))
        f = lambda c: float(c); W = o.Z[:, -1]@(s.now@o.Z[:, -1])
    else:
        sc = get(w); w0 = Volume.wants
        if w == 'bare': Volume.wants = lambda s: {}
        if w == 'split':
            import core.steps as cs; src = open(cs.__file__).read().replace("cells.setdefault((key[4]-a, key[5]-b), [])", "cells.setdefault((key[4]-a, key[5]-b, key[1], key[2]), [])").replace("sorted(cells.items())", "sorted(cells.items(), key=str)"); exec(compile(src.replace('from .', 'from core.'), 'x', 'exec'), cs.__dict__)
        if w == 'bare':                                                        # the squeeze law stays, its functions go: nothing can change volume
            o = oldscene.solve(dict(sc, bodies=[dict(sc['bodies'][0], mat=dict(sc['bodies'][0]['mat'], lam=None))]), h, off)
        else: o = oldscene.solve(sc, h, off)
        d['sec'] = round(time.time()-t, 1); d['N'] = o.info['unknowns']; m = len(sc['loads']); d['steps'] = steps(o.a, sc); d['P'] = [float('%.10g' % x) for x in np.diag(o.P)]; d['W'] = o.W
        if w not in ('split', 'st'):
            R = [mref.sample(sc, mref.Ref(sc, q)) for q in (.4, .2)]; z = mjudge.score(sc, o, R[1]); y = np.diag(R[0]['P'])/np.diag(R[1]['P'])-1; d['truth_moves_pct'] = r3(100*abs(y).max()); d.update({k: r3(100*np.array(v)) for k, v in z.items() if k in ('single', 'mix', 'W', 'flow', 'near', 'squeeze', 'net', 'vol')})
            for q, r in zip((.4, .2), [mref.Ref(sc, q) for q in (.4, .2)] if K else ()):          # K x change of volume against the pressure of the truth, not against differences of its speed
                j = r.tag == 1; Y = r.Xq[j].reshape(-1, 2); L = np.einsum('ta,qa->tq', r.L[:, 0][r.pd[j]], mref.LAM).ravel()*0; g = r.w[j].ravel(); D = o.a.value('v', Y, 1, 'slope'); A = K*(D[..., 0, 0]+D[..., 1, 1]); B = np.stack([np.einsum('ta,qa->tq', r.L[:, i][r.pd[j]], mref.LAM).ravel() for i in range(m)]); S = np.sign((A[:m]*B*g).sum()); d['pressure_pct_%g' % q] = r3(100*np.sqrt((((A[:m]-S*B)**2)@g)/((B**2)@g)))
            X = ms.points(sc)[0]; X = X[o.a.sp.G.where(X) == 0]; G = o.a.value('v', X, 0, 'slope'); d['fluid_div'] = r3(np.sqrt(((G[..., 0, 0]+G[..., 1, 1])**2).mean()/(G**2).mean()))
        Volume.wants = w0
    d['all'] = round(time.time()-t, 1); print(json.dumps(d), flush=True)
