"""prescribed paths through the lattice: force of every step and its jumps. case n key=value ..."""
import sys, json, time
from flow import *
room = lambda: box((.03, .02), 7.3, 7.1, 0, True); O = np.array([-4.5, -4.5])
def tri(p, th): z = th+np.array([.2, 2.2, 4.5]); return Poly(np.array(p)+.8*np.stack([np.cos(z), np.sin(z)], 1), cen=p)
rect = lambda *L: (lambda p, th: [box(p, *L, th)])
def ring(p, th, a=.8, b=.45, n=12):
    z = th+np.arange(n+1)*2*np.pi/n; e = np.stack([np.cos(z), np.sin(z)], 1); return [Poly(np.array(p)+np.array([b*e[k], a*e[k], a*e[k+1], b*e[k+1]]), rid='ring', cen=p) for k in range(n)]
def rotor(p, th):
    R = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); Q = [Poly(np.array(p)+np.array([[-.25, -.25], [.25, -.25], [.25, .25], [-.25, .25]])@R(th).T, rid='r', cen=p)]
    return Q+[Poly(np.array(p)+np.array([[.25, -.03], [.9, -.03], [.9, .03], [.25, .03]])@R(th+k*np.pi/2).T, rid='r', cen=p) for k in range(4)]
# bodies(place, angle), direction, spin, density, length of path
CASES = dict(box=(rect(1.25, .7), .9, 0., 100., 1.), disc=(lambda p, th: [Disc(p, .45)], 1.3, 0., 100., .7), tri=(lambda p, th: [tri(p, th)], .6, .4, 100., .8), plate=(rect(2.2, .06), 2.2, 0., 100., .5), turn=(rect(1.5, .3), .2, 1., 10., .7), small=(lambda p, th: [Disc(p, .15)], 2.5, 3., 100., .5),
             side=(lambda p, th: [box(p, 1.25, .7, 0.)], .9, 0., 100., .6), ring=(lambda p, th: ring(p, th), .7, 1., 100., .4), rotor=(lambda p, th: rotor(p, th), .5, 1., 100., .4),
             gap=(lambda p, th: [box(p, 1.4, .06, .5), box(np.array(p)+1.6*np.array([np.cos(.5), np.sin(.5)]), 1.6, .06, .5)], 2., 0., 100., .4),
             two=(lambda p, th: [Disc(p, .5), box((1.6, .9), .8, .5, .3)], .6, 0., 100., .7))
def path(case):
    mk, an, w, rho, L = CASES[case]; d = np.array([np.cos(an), np.sin(an)]); p0 = np.array([-.41, .23])
    def at(t):
        p = p0+t*d; b = mk(p, .37+w*t); q = [0., 0., 0.]*len({x.rid if x.rid else i for i, x in enumerate(b)})
        for k in range(1 if case == 'two' else len(q)//3): q[3*k:3*k+3] = [*d, w]
        if case == 'gap': pass
        return b, np.array(q)
    return at, rho, L
def run(case, n, f=1., ramp=None, L=None, ox=0., ng=7, tmax=3000, imp=None, T0=0.):
    import pr
    if imp is not None: pr.IMP = int(imp)
    tag = pr.IMP; 
    at, rho, L0 = path(case); L = L or L0; o = O+[.21+ox, -.17]; dt = 1/n; N = int(round(L*n)); t0 = time.time(); b, q = at(T0); S = space([room()]+b, o, 9, f=f, rho=rho, ng=ng, ramp=ramp); u = start(S, q); R = []
    for k in range(N):
        b, q = at(T0+(k+1)*dt); T = space([room()]+b, o, 9, f=f, rho=rho, ng=ng, ramp=ramp, old=S, dt=dt); u, F, e = step(S, u, T, q, dt); S = T
        y = min(S.tl.values(), default=1); R.append([T0+(k+1)*dt, *[sum(F[i::3]) for i in range(3)], e, len(S.tree.L), len(S.P), y, float(np.abs(S.volR@u).max()), S.res, int(getattr(S, 'odd', 0))])
        if time.time()-t0 > tmax or not np.isfinite(F).all(): break
    R = np.array(R); np.savetxt(f'F_{case}_{n}_{f:g}_{ramp}_{ox:g}_{tag}.txt', R, '%.8g'); m = min(max(int(.15*N), 2), len(R)-2); F = R[m:, 1:3]; Fm = np.sqrt((F**2).sum(1).mean()); J = np.hypot(*np.diff(F, axis=0).T)/Fm; w = np.argsort(-J)[:5]
    print(json.dumps(dict(case=case, n=n, f=f, ramp=ramp, imp=tag, ox=ox, ng=ng, steps=len(R), want=N, Fm=Fm, jump=J[w].tolist(), at=R[m+1:, 0][w].tolist(), med=float(np.median(J)), cells=float(np.median(R[:, 5])), part=float(np.median(R[:, 6])), up=float(R[:, 4].max()), young=float(R[:, 7].min()), net=float(R[:, 8].max()), res=float(R[:, 9].max()), odd=float(R[:, 10].max()), sec=time.time()-t0)), flush=True)
if __name__ == '__main__':
    k = dict(x.split('=') for x in sys.argv[3:])
    for c in sys.argv[1].split(','):
        for n in sys.argv[2].split(','): run(c, int(n), **{a: float(b) if a != 'ng' else int(b) for a, b in k.items()})
