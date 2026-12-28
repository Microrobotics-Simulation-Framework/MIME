"""python run.py OUT TASK ...   tasks print one JSON line per case. Truth: mref (fitted triangles, quadratic speed, broken linear pressure), read at two mesh sizes."""
import sys, json, time, math, numpy as np, scipy.sparse.linalg as sla
from coat import Coat, Arc, worst; import scen
import os
REP = int(os.environ.get('REP', 0)); C = (4.2, 3.1)            # REP = 1: card 2's repair, the same closer knots beside every face, inside and out: thirds down to a third of the thickness
def ladder(ar, top=(1., .45, .15)):              # knot depths: thirds, down to the length of the thinnest layer
    q = list(top); L = ar**-.5 if ar else 1.
    while q[-1] > .8*L: q.append(q[-1]/3)
    return tuple(q[::-1])
def coat(a, b, mp, mu, ar=0., half=False, L=None, **kw):
    f = .5 if half else 1.; cs = ladder(ar/f**2 if ar else 0.); tip = tuple(t for t in cs if t <= .15) if ar else (.05, .15)
    if REP and not ar:
        q = [.15, .05]
        while q[-1] > 1.01*b/3: q.append(q[-1]/3)
        cs = tuple(q[::-1])+(.45, 1.); tip = tuple(q)
    if half: cs = tuple(np.unique(np.r_[cs, .3, .7]))
    d = dict(h=1.*f, hb=.5*f, px=4, py=3, w0=1., cs=cs, tip=tip, nin=max(1, math.ceil(b/(.6*f))), ng=6, nr=6, ar=ar); d.update(kw); import mref
    t = time.time(); s = Coat(a, b, mp, mu, **d).solve(L or scen.loads(mp, a, b), mref.force); s.sec = time.time()-t; return s
def truth(a, b, mp, mu, ar=0., k=0., q=.5, L=None):
    import mref; sc = scen.scene(mp, a, b, mu, ar, k, n=160 if mp.k else 1, L=L); r = mref.Ref(sc, q); return r
def pct(P, Q, keep): P, Q = P[np.ix_(keep, keep)], Q[np.ix_(keep, keep)]; e = 100*np.diag(P)/np.diag(Q)-100; w = worst(P, Q); return dict(single=e.round(2).tolist(), mix=[round(100*float(x), 2) for x in w])
SH = dict(block=(1.6, 1.2), sheet=(4., .05), thin=(4., .01), bar=(2., .3))
def main():
    out = open(sys.argv[1], 'a')
    def put(d): out.write(json.dumps(d)+'\n'); out.flush(); print(json.dumps(d), flush=True)
    for task in sys.argv[2:]:
        kind, *v = task.split(':')
        if kind in ('one', 'gap'):                 # one:shape:mu:curv:ar   gap:shape:mu:angle:gap:ar
            sh, mu = v[0], float(v[1]); a, b = SH[sh]
            if kind == 'one': kc, ar = float(v[2]), float(v[3]); mp = Arc(C, .2, kc); fl = False
            else: th, g, ar = float(v[2]), float(v[3]), float(v[4]); mp = Arc((4.2, g+b/2*math.cos(th)+a/2*abs(math.sin(th))), th, 0.); fl = True
            keep = [0, 1, 2, 3, 5] if sh in ('sheet', 'thin') and not mp.k else list(range(6)); t = time.time(); r2 = truth(a, b, mp, mu, ar, q=.7); r = truth(a, b, mp, mu, ar, q=.45)
            put(dict(task=task, who='truth .7 against .45', **pct(r2.Pm, r.Pm, keep), n=r.n, sec=round(time.time()-t)))
            for nm, kw in (('cell 1', {}), ('cell 1, more points', dict(ng=10, nr=10)), ('cell 1/2', dict(half=True)), ('cell 1/2, coat 1/2', dict(half=True, w0=.5, cs=(.1, .3, .6, 1.))), ('extra', eval(os.environ.get('EXTRA', '{}')))):
                if nm == 'extra' and not kw: continue
                s = coat(a, b, mp, mu, ar, floor=fl, **kw); put(dict(task=task, who=nm, **pct(s.P, r.Pm, keep), n=s.N, own=s.np, pts=s.npt, res=float('%.1g' % s.res), sec=round(s.sec, 1)))
        if kind == 'shift':                        # shift:shape:mu:curv:ar:ng   ten places of the room's lattice under one scene
            a, b = SH[v[0]]; mu, kc, ar, ng = float(v[1]), float(v[2]), float(v[3]), int(v[4]); P = []
            for j in range(10): s = coat(a, b, Arc(C, .2, kc), mu, ar, ng=ng, nr=ng, off=((.37+.1*j) % 1, (.21+.3*j) % 1)); P.append(np.diag(s.P))
            P = np.array(P); put(dict(task=task, spread=(100*(P.max(0)-P.min(0))/P.mean(0)).round(3).tolist()))
        if kind == 'bend':                         # bend:mu:ar:ng   curvature 0 to .5 while the sheet also drifts; bump = distance from a smooth curve (degree 8)
            mu, ar, ng = float(v[0]), float(v[1]), int(v[2]); P = []; x = np.linspace(-1, 1, 41)
            for z in x: s = coat(4., .05, Arc((4.2+.3*z, 2.6+.2*z), .2+.1*z, .25*(z+1)), mu, ar, ng=ng, nr=ng); P.append(np.diag(s.P))
            P = np.array(P); f = np.stack([np.polynomial.chebyshev.chebval(x, np.polynomial.chebyshev.chebfit(x, p, 8)) for p in P.T], 1); st = np.abs(np.diff(P/f, axis=0)).max(0); put(dict(task=task, bump=(100*np.abs(P/f-1).max(0)).round(3).tolist(), step=(100*st).round(3).tolist()))
        if kind == 'hole':                         # hole:shape:gap   a body held in place, the room's water stirred: water through the gap under it
            a, b = SH[v[0]]; g = float(v[1]); mp = Arc((4.2, g+b/2), 0., 0.); L = [dict(body=-1, f0=[0., 0.], A=[[0., -1.], [1., 0.]], c=[4.2, 3.]), dict(body=-1, f0=[0., 0.], A=[[0., -1.], [0., 0.]], c=[4.2, 3.])]
            sc = scen.scene(mp, a, b, None, L=L); sc['given'] = [[0., 0., 0.]]; import mref; r = mref.Ref(sc, .5); y = (np.polynomial.legendre.leggauss(12)[0]+1)/2*g; w = np.polynomial.legendre.leggauss(12)[1]/2*g; Q = r.flow(np.stack([0*y+4.2, y], 1))[:2, :, 0]@w
            for nm, kw in (('cell 1', {}), ('cell 1/2', dict(half=True))): s = coat(a, b, mp, 1e6, floor=True, k=1e8, L=L, **kw); q = s.psi(np.zeros(1), np.array([-b/2]))[0]; put(dict(task=task, who=nm, flux=[float('%.5g' % z) for z in q], true=[float('%.5g' % z) for z in Q], err=(100*q/Q-100).round(2).tolist(), power=(100*np.diag(s.P)/np.diag(r.Pm)-100).round(2).tolist()))
        if kind == 'fresh':                        # fresh:SEED:j   shape, stiffness, bend, tilt, gap, density drawn; truth .5
            rg = np.random.default_rng([int(v[0]), int(v[1])]); a = float(rg.uniform(1.2, 4.2)); b = float(np.exp(rg.uniform(math.log(.015), math.log(1.2)))); b = min(b, a/1.3); mu = float(10**rg.uniform(-1, 5)); ar = float(rg.choice([0., 0., 10**rg.uniform(1, 4)])); fl = bool(rg.random() < .5)
            if fl: kc = 0.; th = float(rg.uniform(-.35, .35)); g = float(np.exp(rg.uniform(math.log(.004), math.log(.6)))); mp = Arc((4.+float(rg.uniform(-.5, .5)), g+b/2*math.cos(th)+a/2*abs(math.sin(th))), th, 0.)
            else: g = 9.; kc = float(rg.uniform(0, .45)); th = float(rg.uniform(-.3, .3)); mp = Arc((4.+float(rg.uniform(-.3, .3)), 2.4+float(rg.uniform(-.2, .5))), th, kc)
            r = truth(a, b, mp, mu, ar, q=.5); d = dict(a=a, b=b, mu=mu, ar=ar, bend=kc, tilt=th, gap=g); keep = [0, 1, 2, 3, 5] if not kc else list(range(6))
            for nm, kw in (('cell 1', {}), ('cell 1/2', dict(half=True))): s = coat(a, b, mp, mu, ar, floor=fl, **kw); put(dict(task=task, who=nm, **pct(s.P, r.Pm, keep), n=s.N, pts=s.npt, sec=round(s.sec, 1), **{k: float('%.3g' % z) for k, z in d.items()}))
        if kind == 'land':                         # land:shape:tilt:ar:ng   body sinks towards the floor and drifts; 61 poses, gap .6 to .01; bump from a smooth curve in log
            a, b = SH[v[0]]; th, ar, ng = float(v[1]), float(v[2]), int(v[3]); x = np.linspace(-1, 1, 61); P = []
            for z in x: g = math.exp((math.log(.01)*(1+z)+math.log(.6)*(1-z))/2); s = coat(a, b, Arc((4.2+.4*z, g+b/2*math.cos(th)+a/2*abs(math.sin(th))), th), 100., ar, floor=True, ng=ng, nr=ng); P.append(np.log(np.diag(s.P)))
            P = np.array(P); f = np.stack([np.polynomial.chebyshev.chebval(x, np.polynomial.chebyshev.chebfit(x, p, 12)) for p in P.T], 1); D = 100*np.diff(P-f, axis=0); put(dict(task=task, bump=(100*np.abs(P-f).max(0)).round(3).tolist(), step=np.abs(D).max(0).round(3).tolist()))
        if kind == 'solver':                       # solver:shape:mu:curv:ar:half   steps with two blocks (room | body), each solved exactly
            a, b = SH[v[0]]; s = coat(a, b, Arc(C, .2, float(v[2])), float(v[1]), float(v[3]), half=v[4] in '12', **(dict(w0=.5, cs=(.1, .3, .6, 1.)) if v[4] == '2' else {})); K = s.K.tocsr(); A = sla.splu(K[:s.np, :s.np].tocsc()); B = sla.splu(K[s.np:, s.np:].tocsc()); M = sla.LinearOperator(K.shape, lambda x: np.r_[A.solve(x[:s.np]), B.solve(x[s.np:])]); st = []
            for j in range(s.b_.shape[1]):
                n = [0]
                def cb(x): n[0] += 1
                x, info = sla.cg(K, s.b_[:, j], rtol=1e-8, maxiter=600, M=M, callback=cb); e = (s.b_[:, j]@x)/(s.b_[:, j]@s.c_[:, j])-1; st.append([n[0], float('%.1e' % e)])
            put(dict(task=task, n=s.N, steps=st))
if __name__ == '__main__': main()
