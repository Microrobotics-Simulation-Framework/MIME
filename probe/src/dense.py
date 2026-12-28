import sys, json, time
from film import *
out = open(sys.argv[1], 'a')
for t in sys.argv[2:]:
    nm, mu, ar, mode = t.split(':'); mu, ar = float(mu), float(ar); ref = None
    for f in (1., .5):
        base = disc(.8, 720) if nm == 'disc' else ell(mode='one') if nm == 'L' else boxshape(1.6, 1.2); sh = base if nm != 'L' else smoothshape(base, mode == 'dn'); near = [.15, .05]
        while near[-1] > .8*ar**-.5: near.append(near[-1]/3)
        b = Body(sh, Rigid((4.1, 3.05), .2), mu, hb=.5*f, fit=nm == 'box', near=tuple(near), share='box' if nm == 'L' else 'way'); sc = Scene([b], h=f, rho=ar); L = loads(b, 0, mu < 1e5); W = [b.world()]; cr = W if nm != 'disc' else []; ly = .5*ar**-.5
        if ref is None: q = [FEM(sc, mesh(W, sc.room, fsize(W, sc.room, a, lo, .5, .002, cr)), L) for a, lo in ((.4, 1.2*ly), (.25, .8*ly))]; ref = q[1]; tr = float(abs(pct(q[0].P, ref.P)[0]).max())
        x, w, lab = mpts(mesh(W, sc.room, fsize(W, sc.room, .35, 1.5*ly, .3, .004, cr)), 5); sc.assemble(x, w, lab, L).solve(); e, lo, hi = pct(sc.P, ref.P); r = dict(task=t, cell=f, err=e.round(2).tolist(), mix=[round(float(lo), 2), round(float(hi), 2)], truth=round(tr, 2), n=sc.nlive, pts=len(x)); print(json.dumps(r), flush=True); out.write(json.dumps(r)+'\n'); out.flush()
