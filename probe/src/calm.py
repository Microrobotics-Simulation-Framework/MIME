"""calm: small moves; python calm.py OUT kind:n ...  Bump = off a smooth curve (Chebyshev degree 12) in % of the power; range = how far the power moves in all"""
import sys, json, time
from look import *
def path(k, z):
    B = lambda s, c, th=0., mu=1e6, **q: Foot(s, Rigid(c, th), mu, **q); C = (4.2+.5*z, 3.05+.15*z)
    if k == 'dense': return FScene([B(boxshape(1.6, 1.2), C, .3)], rho=1000.)
    if k == 'rest': return FScene([B(boxshape(1.6, 1.2), C, .3)])
    if k == 'turn': return FScene([B(boxshape(1.6, 1.2), (4.2, 3.05), .8*(1+z))], rho=1000.)
    if k == 'rotor': return FScene([B(sh_.rotor(), C, .5*z, 100., fine=4)], rho=1000.)
    if k == 'bend': return FScene([Foot(boxshape(3., .1), Bend(C, .2, .55+.5*z), 100., seg=.08)], rho=1000.)
    if k == 'slidet': t = .1; return FScene([B(boxshape(1.6, 1.2), (4.2-.4*z, 3.05-.6-.025)), B(boxshape(1.6, 1.2), (4.2+.4*z, 3.05-.025+.05+.6*math.cos(t)+.8*math.sin(t)), t)])
    if k == 'sheets': return FScene([B(boxshape(3., .1), (4.2-.4*z, 3.05-.075), 0., 100.), B(boxshape(3., .1), (4.2+.4*z, 3.05+.075), 0., 100.)])
    if k == 'land': g = 10**(-1.4+.9*z); return FScene([B(disc(.8, 120), (4.2+.3*z, .8+g))])      # gap .3 to .005
    if k == 'press': return FScene([B(boxshape(1.6, 1.2), (4.2, 2.4), 0., 100.), B(boxshape(.3, 1.), (4.2+.9*z, 2.4+.6+.03+.5))])   # a post sliding over a soft block and off its end
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for t in sys.argv[2:]:
        k, n = t.split(':'); x = np.linspace(-1, 1, int(n)); P = []; s0 = time.time()
        for z in x: sc = path(k, z); W = [b.world() for b in sc.b]; P.append(np.diag(sc.assemble(*pts(sc, W), ld(sc)).solve().P))
        P = np.log(np.array(P)); C = np.polynomial.chebyshev; f = np.stack([C.chebval(x, C.chebfit(x, p, 12)) for p in P.T], 1); D = 100*(P-f); r = dict(task=t, bump=np.abs(D).max(0).round(3).tolist(), step=np.abs(np.diff(D, axis=0)).max(0).round(3).tolist(), range=(100*(P.max(0)-P.min(0))).round(1).tolist(), P=np.exp(P).round(7).tolist(), sec=round(time.time()-s0)); print(json.dumps({a: b for a, b in r.items() if a != 'P'}), flush=True); out.write(json.dumps(r)+'\n'); out.flush()
