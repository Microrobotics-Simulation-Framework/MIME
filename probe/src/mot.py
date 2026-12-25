"""prescribed paths of one or several bodies through the lattice: force, energy and false momentum of every step"""
import sys, json, time
import scn, one, onem
from scn import *
MOD = onem if 'mod=new' in sys.argv else one; one = MOD; Space = MOD.Space; ALL = MOD.ALL
FO = dict(all=ALL, xtie=dict(ALL, tie=0), pres=PRES); TAG = 'new' if MOD is onem else 'old'
def tri(p, th): z = th+np.array([.2, 2.2, 4.5]); return Poly(np.array(p)+.8*np.stack([np.cos(z), np.sin(z)], 1))
rect = lambda *L: (lambda p, th: [box(p, *L, th)])
# bodies(place, angle), cell size at them, direction, spin, density, length of path
CASES = dict(box=(rect(1.25, .7), .5, .9, 0., 100., 1.), disc=(lambda p, th: [Disc(p, .45)], .28, 1.3, 0., 100., 1.), tri=(lambda p, th: [tri(p, th)], .5, .6, .4, 100., 1.), plate=(rect(2.2, .02), .3, 2.2, 0., 100., .7), knife=(rect(1.7, .035), .3, .75, 0., 100., .7),
             turn=(rect(1.5, .3), .3, .2, 1., 10., .7), small=(lambda p, th: [Disc(p, .15)], .09, 2.5, 3., 100., .5), fast=(rect(1.2, .5), .5, 1.1, 0., 1000., .7),
             gap=(lambda p, th: [box(p, 1.4, .04, .5), box(np.array(p)+1.6*np.array([np.cos(.5), np.sin(.5)]), 1.6, .04, .5)], .3, 2., 0., 100., .4),       # two ends .1 apart
             close=(lambda p, th: [box(np.array(p)+[2.62, 0], 2.8, .3, 0.)], .3, 0., 0., 100., .3),                                                  # a thick flat end shuts on the room's wall
             shut=(lambda p, th: [box(np.array(p)+[2.62, 0], 2.8, .05, .04)], .3, 0., 0., 100., .5))                                                              # end slides into the room's wall on the way
def run(case, n, form, L=None, CRv=None, fine=1., ox=0.):
    mk, z, an, w, rho, L0 = CASES[case]; L = L or L0; one.REACH = .5; one.CR = min(1., 10/rho) if CRv is None else CRv; cfg = FO[form]; o = O+[.21+ox, -.17]; dt = 1/n; d = np.array([np.cos(an), np.sin(an)]); p = np.array([-.41, .23]); th = .37; t0 = time.time(); N = int(round(L*n))
    def space(p, th, old): b = mk(p, th); return Space([Src(lev(z)*fine, q) for q in b], [cont()]+b, cfg, o, 9, old=old, rho=rho, ng=5).matrices().bodymass([rho]*len(b))
    def rate(p, th, b): return np.concatenate([[*(d+w*np.array([-(B.c-p)[1], (B.c-p)[0]])), w] for B in b])
    S = space(p, th, None); q = rate(p, th, S.solids); S.resist(); u = S.u@q; E = .5*u@S.MM@u; F = []; G = []; nup = 0; up = -1; fm = []; res = 0; young = []; nreg = []
    for k in range(N):
        ut = S.transport(u, dt); fm.append(np.hypot(*S.fm)); p = p+dt*d; th += dt*w; old = S; S = space(p, th, old); q = rate(p, th, S.solids)
        c = old.at(S.X, [ut])[0]; r = S.rho*(S.V[0].T@(S.W*c[:, 0])+S.V[1].T@(S.W*c[:, 1])); r[2*S.ns:] += S.mb[2*S.ns:]*ut[2*old.ns:]; K = S.MM/dt+S.A
        fr = np.arange(2*S.ns); u = np.zeros(S.N); u[2*S.ns:] = q; x, pr = S.kkt(K, fr)((r/dt-K@u)[fr][:, None], -(S.B@u)[:, None]); u[fr] = x[:, 0]; f = (K@u-r/dt+S.B.T@pr[:, 0])[2*S.ns:]; F.append([sum(f[0::3]), sum(f[1::3]), sum(f[2::3])]); res = max(res, S.res)
        E1 = .5*u@S.MM@u; g = (E1-E-dt*f@q)/max(E, 1e-300); nup += g > 1e-9; up = max(up, g); E = E1; young.append(min(getattr(S, 'tl', {0: 1}).values(), default=1)); nreg.append(int(S.nreg))
        if not np.isfinite(E): print('# not finite at step', k, p); F.pop(); break
        if time.time()-t0 > 3300: break
    F = np.array(F); F = F.reshape(-1, 3); m = max(min(max(int(.2*N), 2), len(F)-2), 0); Fm = np.sqrt(np.mean(F[m:, :2]**2)*2); J = np.hypot(*np.diff(F[m:, :2], axis=0).T)/Fm; h = np.sort(J)[::-1]
    T = np.arange(1, len(F))/n+1/n; big = np.argsort(-np.hypot(*np.diff(F[:, :2], axis=0).T))[:4]; out(mod=TAG, ox=ox, big=[(float(T[j]), float(np.hypot(*(F[j+1, :2]-F[j, :2])))) for j in big], case=case, n=n, form=form, CR=one.CR, fine=fine, steps=len(F), want=N, Fm=Fm, mean=F[m:, :2].mean(0), jump=h[0], jump5=h[min(4, len(h)-1)], med=np.median(J), at=int(J.argmax())+m+1, up=up, nup=nup, fm=max(fm)/Fm, res=res, young=np.array(young)[J.argmax()+m+1], nreg=max(nreg), sec=time.time()-t0)
    np.savetxt(f'F_{TAG}_{case}_{n}_{form}_{one.CR:g}_{fine:g}_{ox:g}.txt', np.c_[F, young, nreg], '%.7g')
if __name__ == '__main__':
    kw = dict(x.split('=') for x in sys.argv[3:])
    for n in sys.argv[2].split(','):
        for f in kw.get('form', 'all').split(','): run(sys.argv[1], int(n), f, CRv=float(kw['CR']) if 'CR' in kw else None, L=float(kw['L']) if 'L' in kw else None, fine=float(kw.get('fine', 1)), ox=float(kw.get('ox', 0)))
