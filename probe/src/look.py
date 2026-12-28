"""where the miss of the volume change inside a squeezed sheet sits: python look.py SCENE OPT=v,.. .."""
import sys, numpy as np, mscene as ms, mref, srun, mform_sf as mf
n = sys.argv[1]; sc = srun.get(n); r = mref.Ref(sc, .4); P = np.array(sc['bodies'][0]['poly']); th, sh = sc['frame']; X, e = ms.within(P, 4000); L = ms.rot(X-np.array(sh), -th)
def dv(f, X, e): return ms.divergence(f, P)
X = ms.within(P)[0]; q = ms.rot(X-np.array(sh), -th); d = ms.divergence(r.flow, P); xm = q[:, 0].mean(); hx = abs(q[:, 0]-xm).max(); t_ = ms.width(P); edge = hx-abs(q[:, 0]-xm); w = ms.outline(P); N0 = r.flow(w[:, :2])
W = ms.rot(w[:, :2]-np.array(sh), -th); ew = hx+.0-abs(W[:, 0]-xm)
for a in sys.argv[2:]:
    keep = dict(mf.OPT)
    for z in a.split(','):
        if '=' in z: k, v = z.split('='); mf.OPT[k] = type(mf.OPT[k])(float(v))
    o = mf.solve(sc); D = ms.divergence(o.flow, P); V = o.flow(w[:, :2]); f = o.form; mf.OPT.clear(); mf.OPT.update(keep); print(a, o.info)
    for j in range(len(sc['loads'])):
        E = (D[j]-d[j])**2; tot = (d[j]**2).sum(); s = [round(100*np.sqrt(E[(edge >= u*t_) & (edge < v*t_)].sum()/tot), 2) for u, v in ((0, .5), (.5, 1), (1, 2), (2, 4), (4, 99))]; av = [(round(float(D[j][m].mean()), 3), round(float(d[j][m].mean()), 3)) for m in (edge < .3*t_, (edge > 1*t_) & (edge < 2*t_), edge > 4*t_)]; dn = np.einsum('nd,nd->n', V[j]-N0[j], w[:, 2:]/np.hypot(*w[:, 2:].T)[:, None]); print('  load', j, 'miss %.1f' % (100*np.sqrt(E.sum()/tot)), 'by distance from the end (thicknesses 0 .5 1 2 4)', s, 'mean change got/true: tip, 1-2, middle', av, 'outline speed miss, normal, max near end %.4f, middle %.4f' % (abs(dn[ew < 2*t_]).max(), abs(dn[ew > 4*t_]).max()), 'scale %.4f' % abs(N0[j]).max())
