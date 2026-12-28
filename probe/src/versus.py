"""python versus.py GEN SEED FIRST LAST [cell]: scenes of r7co2's frozen generator (GEN fresh or fresh2), its frozen code and mine, both against my triangles"""
import sys, json, time, os, importlib, numpy as np
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'co2'))
from tri import mesh, points, fem
from form import Form, Body, Aff, Bent, compare
import tri
G = importlib.import_module(sys.argv[1]); seed, a, z = map(int, sys.argv[2:5]); cell = float(sys.argv[5]) if len(sys.argv) > 5 else 1.
OPT = dict(v.split('=') for v in sys.argv[6].split(',')) if len(sys.argv) > 6 else {}
r2 = lambda v: [round(float(q), 2) for q in v]
for n in range(a, z):
    try:
        sc, d = G.make(seed, n, cell); W = [b.world() for b in sc.b]; L = G.ld(sc); rho = float(sc.rho); room = tuple(sc.room); t = time.time(); f = float(OPT.get('f', 1)); Ps = []
        for g in (1.5*f, f): M = mesh(W, room, g, layer=rho**-.5 if rho else None); Ps.append(fem(M, [b.mu for b in sc.b], L, rho=rho)[0])
        o0, o1 = compare(Ps[0], Ps[1]); R = dict(scene=n, cell=cell, **d, own=round(float(abs(o0).max()), 2), ownmix=round(float(abs(o1).max()), 2), tri=len(M[1]), st=round(time.time()-t, 1))
        if OPT.get('its', '1') == '1':
            try: x, w, lab = G.pts(sc, W, 5, cell); sc.assemble(x, w, lab, L).solve(); e, m = compare(sc.P, Ps[1]); R.update(co2=r2(e), co2mix=r2([m[0], m[-1]]), co2n=sc.nlive)
            except Exception as ex: R.update(co2=repr(ex)[:80])
        t = time.time(); bs = []
        for b, w_ in zip(sc.b, W):
            mp = Bent(b.mp.c, b.mp.th, b.mp.k) if hasattr(b.mp, 'k') else Aff(b.mp.c, b.mp.th); X = np.stack([q[0] for q in b.mp.inv(w_)], 1); bs.append(Body(X, mp, b.mu, hb=float(OPT.get('hb', .5))*cell, rf=float(OPT.get('rf', 1.6)), nfine=int(OPT.get('nf', 3)), seg=.1))
        F = Form(bs, room, h=cell*float(OPT.get('room', 1)), rho=rho, wn=bool(int(OPT.get('wn', 0))), prod=bool(int(OPT.get('prod', 0))), open_=bool(int(OPT.get('open', 1))), ww=int(OPT.get('ww', 2)), sp=int(OPT.get('sp', 0)), near=eval(OPT['near'].replace('/', ',')) if 'near' in OPT else (.1, .5)); P = F.solve(points(M if 'fp' not in OPT else mesh(W, room, float(OPT['fp']), layer=rho**-.5 if rho else None), int(OPT.get('q', 5))), L); e, m = compare(P, Ps[1]); R.update(mine=r2(e), minemix=r2([m[0], m[-1]]), N=F.N, rank=F.rank, sm=round(time.time()-t, 1), opt=OPT)
    except Exception as ex: R = dict(scene=n, failed=repr(ex)[:200])
    print(json.dumps(R), flush=True)
