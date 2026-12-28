import sys, json, time
from pts import *
def path(kind, z, rule):                           # z from -1 to 1
    B = lambda a, b, c, th=0., mu=1e6, **k: Body(boxshape(a, b), Rigid(c, th), mu, **k); near3 = (.15, .05, .0167)
    if kind == 'straight': return Scene([B(1.6, 1.2, (4.2+.5*z, 3.05+.15*z), 0., near=near3)], rho=1000., rule=rule)
    if kind == 'tilted': return Scene([B(1.6, 1.2, (4.2+.5*z, 3.05+.15*z), .3, near=near3)], rho=1000., rule=rule)
    if kind == 'turn': return Scene([B(1.6, 1.2, (4.2, 3.05), .8*(1+z), near=near3)], rho=1000., rule=rule)
    if kind == 'disc': return Scene([Body(SH_D, Rigid((4.2+.5*z, 3.05+.15*z), 0.), 1e6, fit=False)], rule=rule)
    if kind in ('slide', 'slidet'): t = .1*(kind == 'slidet'); return Scene([B(1.6, 1.2, (4.2-.4*z, 3.05-.6-.025)), B(1.6, 1.2, (4.2+.4*z, 3.05-.025+.05+.6*math.cos(t)+.8*math.sin(t)), t)], rule=rule)
    if kind == 'sheets': return Scene([B(3., .1, (4.2-.4*z, 3.05-.05-.025), 0., 100.), B(3., .1, (4.2+.4*z, 3.05+.05+.025), 0., 100.)], rule=rule)
    if kind == 'discs': return Scene([Body(SH_D, Rigid((4.2-.4*z, 3.05-.825), 0.), 1e6, fit=False), Body(SH_D, Rigid((4.2+.4*z, 3.05+.825), 0.), 1e6, fit=False)], rule=rule)
SH_D = disc(.8, 240)
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for t in sys.argv[2:]:
        kind, rule, ng, n = t.split(':'); ng, n = int(ng), int(n); x = np.linspace(-1, 1, n); P = []; s0 = time.time()
        for z in x:
            sc = path(kind, z, rule); L = allloads(sc)
            if ng: p, w, lab = fixedpts(sc, ng)
            else: W = [b.world() for b in sc.b]; p, w, lab = mpts(mesh(W, sc.room, fsize(W, sc.room, .45, .06, .35, .008, W)), 6)
            P.append(np.diag(sc.assemble(p, w, lab, L).solve().P))
        P = np.log(np.array(P)); C = np.polynomial.chebyshev; f = np.stack([C.chebval(x, C.chebfit(x, p, 12)) for p in P.T], 1); D = 100*(P-f); r = dict(task=t, bump=np.abs(D).max(0).round(4).tolist(), step=np.abs(np.diff(D, axis=0)).max(0).round(4).tolist(), range=(100*(P.max(0)-P.min(0))).round(2).tolist(), pts=len(p), sec=round(time.time()-s0)); print(json.dumps(r), flush=True); out.write(json.dumps(r)+'\n'); out.flush()
