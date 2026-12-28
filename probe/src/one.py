import sys, json, time, os
from shapes import *
def tasks(): return {'disc': (disc(.8), ['one']), 'L': (None, ['one', 'each', 'prod']), 'rotor': (None, ['one', 'fin', 'each']), 'taper': (None, ['one', 'each'])}
out = open(sys.argv[1], 'a')
for t in sys.argv[2:]:
    nm, mu, th = t.split(':'); mu, th = float(mu), float(th); mk = dict(disc=lambda m: disc(.8), L=lambda m: ell(mode=m), rotor=lambda m: rotor(mode=m), taper=lambda m: taper(mode=m))[nm]; ref = None
    for mode in (os.environ['MODES'].split(',') if 'MODES' in os.environ else tasks()[nm][1]):
        for half_ in (0, 1):
            f = .5 if half_ else 1.; b = Body(smoothshape(mk('one'), mode == 'dn') if mode in ('d', 'dn') else mk(mode), Rigid((4.1, 3.05), th), mu, hb=.5*f, fit=False, share='box'); sc = Scene([b], h=f); L = loads(b, 0, mu < 1e5); W = b.world(.1); cr = [(p, .004) for p in b.world()] if nm != 'disc' else []
            if ref is None:
                q = [FEM(sc, mesh([W], sc.room, near([W], lo, .35, .5, [(p, e) for p, _ in cr])), L) for lo, e in ((.07, .008), (.04, .002))]; ref = q[1]; print(t, 'truth', ref.n, pct(q[0].P, ref.P)[0].round(3), flush=True)
            s = time.time(); M = mesh([W], sc.room, near([W], .06, .4, .3, [(p, .01) for p, _ in cr])); x, w, lab = mpts(M, 6); sc.assemble(x, w, lab, L).solve(); e, a, z = pct(sc.P, ref.P)
            r = dict(task=t, mode=mode, half=half_, err=e.round(2).tolist(), mix=[round(float(a), 2), round(float(z), 2)], n=sc.nlive, own=b.n, pts=len(x), res=float('%.1g' % sc.res), sec=round(time.time()-s, 1)); print(json.dumps(r), flush=True); out.write(json.dumps(r)+'\n'); out.flush()
