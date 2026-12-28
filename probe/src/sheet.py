"""R7ASK: a soft flat sheet with free ends in the skin form (plane, one viscous step, slow flow or dense).
Faces carry a (potential) and b (normal slope = speed along) as splines in x, shared by both sides, and beta (curvature) on the fluid side; inside the sheet the two faces are joined by cubics.
Ends: the skins stop with value and slope 0 ('strip' before the end); there the room's lattice alone carries sheet and fluid. Told by IDEA.md, part 'rims'."""
import sys, time, math, numpy as np
import mref, mscene as ms
from skin import *
def step5(z): v = np.clip(z.a[0], 0, 1); return z.f(v**3*(10-15*v+6*v*v), 30*v*v*(1-v)**2, 60*v*(1-v)*(1-2*v))
def bub(d, D_, noend, cap):
    """eta and total depth above a face; D_ = distance to the wall ahead (jet)"""
    if noend: D = (D_.pw(-1)+1./noend).pw(-1); H = d+D; return d/H, H
    return eta(d, D_.pw(-2), cap)
def funcs(X, l, t, yc, room, box, h=1., off=(.37, .21), ang=.3, cap=1., noend=0., ns=.5, strip=.5, wl=(.5,), nb=1, layers=(), sf=0):
    x, y = xy(X); W0, H0 = room; xc = W0/2; n = len(X); u = x-xc; v = y-yc; o = []; up, dn = v.a[0] > t/2, v.a[0] < -t/2; ins = ~up & ~dn; over = abs(u.a[0]) < l/2; Z = const(0., n); one = const(1., n)
    wall = np.array([[0, 0], [W0, 0], [W0, H0], [0, H0]], float); dr = sdist(x, y, [(wall[i], wall[(i+1) % 4]) for i in range(4)]); fr = []
    for k in wl: fr.append(1.-(1.+dr/k)*((-1./k)*dr).exp())
    if sf:                                                                # REPAIR 2: a lattice copy that is whole on and in the sheet and dies on the room's walls, by smooth distances (no film told, no ends told)
        Qs = ms.bar(xc, yc, l, t); ds = sdist(x, y, [(Qs[i], Qs[(i+1) % 4]) for i in range(4)]); inn = ins & over; sh = where(inn, one, dr*(dr+ds).pw(-1)); fs = P3(sh); fr = [fs]+(fr if sf > 1 else []); fr += [fs*(1.-sh)*(1.-sh)] if sf > 2 else []
    half = const(.5*t, n); du, Du = where(up & over, v-t/2, half), where(up & over, H0-y, one); dd, Dd = where(dn & over, -1.*v-t/2, half), where(dn & over, 1.*y, one)
    eu, Hu = bub(du, Du, noend, cap); ed, Hd = bub(dd, Dd, noend, cap); cov = where(over & up, 1.-P3(eu), where(over & dn, 1.-P3(ed), where(over & ins, one, Z)))       # 1 on and in the sheet, 0 far
    g = where(over, step5((l/2-u)/strip)*step5((l/2+u)/strip), Z) if strip else where(over, one, Z); W = 1.-g*cov; L = lattice(x, y, h, off, ang, box)
    for f in fr: o += [f*W*q for q in L]
    z = v/t+.5; hi, hj = 3.*z*z-2.*z*z*z, 1.-(3.*z*z-2.*z*z*z); si, sj = t*(z*z*z-z*z), t*(z*(1.-z)*(1.-z))                                                                    # Hermite inside: upper value, lower value, upper slope, lower slope (d/dy)
    prof = [where(up, 1.-P3(eu), where(ins, hi, Z)), where(dn, 1.-P3(ed), where(ins, hj, Z)), where(up, du*(1.-eu)*(1.-eu), where(ins, si, Z)), where(dn, -1.*(dd*(1.-ed)*(1.-ed)), where(ins, sj, Z))]
    for k in range(nb): prof += [where(up, Hu*eu.pw(2+k)*(1.-eu)*(1.-eu), Z), where(dn, Hd*ed.pw(2+k)*(1.-ed)*(1.-ed), Z)]
    for q in layers: prof += [where(up, eu*eu*(1.-eu)*(1.-eu)*Hu*((-1./q)*du).exp(), Z), where(dn, ed*ed*(1.-ed)*(1.-ed)*Hd*((-1./q)*dd).exp(), Z)]
    m = max(3, round(l/ns)); s = (u+l/2)*(m/l); S = [g*b2(s-float(j)) for j in range(-2, m)]                       # all splines times the same end factor g, so that rigid motion passes from skin to lattice unharmed
    for q in prof: o += [where(over, q*b, Z) for b in S]
    return o, len(L), len(S)*len(prof)
def run(l, t, gap, mu, names, a=0., rho=1., q=.8, room=(6., 4.5)):
    l, t, mu, a, q = float(l), float(t), float(mu), float(a), float(q); W0, H0 = room; yc = H0/2 if gap == 'none' else float(gap)+t/2; P = ms.bar(W0/2, yc, l, t); M = ms.mat(mu); sc = ms.scene('x', [[0, 0], [W0, 0], [W0, H0], [0, H0]], [(P, M)], th=0., sh=(0., 0.), a=a)
    R = [mref.Ref(sc, z) for z in (1.4*q, q)]; T = [r.Pm for r in R]; show = lambda A, B: ([round(100*(A[i, i]/B[i, i]-1), 2) for i in range(5)], *worst(A, B)); print('sheet', l, t, gap, 'mu', mu, 'a', a, 'truth own', *show(*T), 'diag', ['%.3g' % z for z in np.diag(T[1])], flush=True); T = T[1]; r = R[1]
    e = r.P[r.T]; X = np.einsum('qa,tad->tqd', mref.LAM, e).reshape(-1, 2); A_ = r.w.ravel(); tag = np.repeat(r.tag, r.w.shape[1]); m_ = np.where(tag == 1, mu, 1.); F = np.stack([mref.force(f, X)*(tag == 1)[:, None] for f in sc['loads']], 2)
    for nm in names.split(','):
        t0 = time.time(); kw = V[nm]; Rr = None; rhs = 0
        for i in range(0, len(X), 9000):
            z = slice(i, i+9000); fs, nl, nsur = funcs(X[z], l, t, yc, room, X, **kw); w = A_[z]; s1 = np.sqrt(w*m_[z]); s2 = np.sqrt(w*a); C = np.stack([np.concatenate([strain(f)[0]*s1, strain(f)[1]*s1]+([s2*f.a[1], s2*f.a[2]] if a else [])) for f in fs], 1); rhs = rhs+np.stack([(w*f.a[2])@F[z][:, 0]-(w*f.a[1])@F[z][:, 1] for f in fs]); Rr = np.linalg.qr(C if Rr is None else np.r_[Rr, C], mode='r')
        d = np.sqrt((Rr**2).sum(0)); ok = d > 1e-9*d.max(); U, sv, Vt = np.linalg.svd(Rr[:, ok]/d[ok]); k = sv > 1e-10*sv[0]; Y = (Vt[k]@(rhs[ok]/d[ok][:, None]))/sv[k][:, None]; print(nm, 'n', len(d), 'lattice', nl, 'surface', nsur, 'cond %.1e' % (sv[0]/sv[-1]), 'err', *show(Y.T@Y, T), 't %.0f' % (time.time()-t0), flush=True)
def worst(A, B):
    import scipy.linalg as sl; e = sl.eigh((A+A.T)/2, (B+B.T)/2, eigvals_only=True); return round(100*(e[0]-1), 2), round(100*(e[-1]-1), 2)
V = {'sf': dict(sf=1), 'sf2': dict(sf=2), 'sf3': dict(sf=3), 'sf_h2': dict(sf=1, h=.5, strip=.25), 'sf2_h2': dict(sf=2, h=.5, strip=.25), 'sf3_h2': dict(sf=3, h=.5, strip=.25, ns=.25), 'sf2_h4': dict(sf=2, h=.25, strip=.1, ns=.25),
     'skin': {}, 'skin2w': dict(wl=(.5, .125)), 'strip.25': dict(strip=.25), 'strip1': dict(strip=.85), 'ns.25': dict(ns=.25), 'nb3': dict(nb=3), 'cap.5': dict(cap=.5), 'h2': dict(h=.5), 'h2ns': dict(h=.5, ns=.25, strip=.25), 'h2nsnb': dict(h=.5, ns=.25, strip=.25, nb=3), 'h4': dict(h=.25, ns=.25, strip=.25),
     'ne': dict(noend=1.), 'ne.5': dict(noend=.5), 'ne_nb3': dict(noend=1., nb=3), 'ne_h2': dict(noend=1., h=.5, ns=.25, strip=.25), 'ne_h2nb': dict(noend=1., h=.5, ns=.25, strip=.25, nb=3), 'rich': dict(noend=1., h=.5, ns=.125, strip=.1, nb=3, wl=(.5, .125)), 'lat': dict(nb=0, strip=.85, ns=5.), 'rich4': dict(noend=1., h=.25, ns=.1, strip=.1, nb=3, wl=(.5, .125))}
if __name__ == '__main__': run(*sys.argv[1:])
