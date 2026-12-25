"""arms: python gen.py CASE ARGS -> one JSON line a solve"""
import sys, json, numpy as np, av, gf, run
def out(**k): print(json.dumps(k), flush=True)
def fB(x, y): return (12 * np.cos(5 * x - .4) * np.sin(4 * y + .2) + 3 * (x - .5) * y, -18 * np.sin(3 * x + .7) * np.cos(5 * y - .1) - 2 * (y - .4))
def reg(shape, kap, mu):
    if shape == 'disc2': return [av.region((0.44, 0.57), 0.23, kap=kap, mu=mu)]
    if shape == 'ell2': return [av.region((0.52, 0.46), 0.28, 0.11, -0.8, kap=kap, mu=mu)]
    if shape == 'disc32': return [av.region((0.55, 0.45), 0.19, kap=kap, mu=mu)]
    if shape == 'ell32': return [av.region((0.47, 0.52), 0.22, 0.15, 0.3, kap=kap, mu=mu)]
    return [av.region((0.47, 0.53), 0.2, kap=kap, mu=mu)] if shape == 'disc' else [av.region((0.47, 0.53), 0.25, 0.13, 0.5, kap=kap, mu=mu)]
def fa1(shape, kap, mu, form, n, **kw):
    m = gf.GF(n, form, reg(shape, kap, mu), rho=10.0, load=fB if shape[-1] == '2' else run.fA, **kw); u = m.solve(eig=n <= 32)
    out(case='a1', shape=shape, kap=kap, mu=mu, form=form, n=n, N=m.nn, P=m.P, res=m.res, eig=m.eig, eigb=m.eigb, EK=float(u @ (m.K @ u)), kw=kw)
def shift(form, n, npt, thr=0.0, blend='chi', jp=1.0):
    ts = np.linspace(0, 1, npt); P = []
    for t in ts: c = (0.47 + t / n, 0.53); m = gf.GF(n, form, [av.region(c, 0.2, kap=1.0)], rho=10.0, load=run.fP(*c), thr=thr, blend=blend, jp=jp); m.solve(); P.append(m.P)
    P = np.array(P); r = P - np.polyval(np.polyfit(ts, P, 2), ts); d = abs(np.diff(P))
    out(case='shift', form=form, n=n, npt=npt, thr=thr, blend=blend + str(int(jp)), Pmean=P.mean(), ripple=abs(r).max() / P.mean(), maxmed=d.max() / np.median(d), P=P.tolist())
def event(form, n, blend='chi', jp=1.0):
    P = {}
    for o in (-1e-3, -1e-5, -1e-7, -1e-9, 0.0, 1e-9, 1e-7, 1e-5, 1e-3):
        c = (11 / 16 - 0.2 + o / n, 0.53); m = gf.GF(n, form, [av.region(c, 0.2, kap=1.0)], rho=10.0, load=run.fA, blend=blend, jp=jp); m.solve(); P[o] = m.P
    out(case='event', form=form, blend=blend, n=n, **{'P%g' % o: v / P[0.0] - 1 for o, v in P.items()}, Pat0=P[0.0])
def film(form, gap, n, kapf=0.0, ngc=10, blend=None, R=0.15, x0=0.3, mu0=1.0, jp=1.0, ret=False):
    r = [av.region((x0, R + gap), R, kap=100.0, p0=1.0, mu=mu0), av.region((0.7, 0.6), 0.12, kap=100.0)]
    e = np.sqrt(2 * R * gap) * 2.0 ** np.arange(-1, 7); e = e[e < 0.2]; xb = np.r_[x0, x0 - e, x0 + e]
    m = gf.GF(n, form, r, rho=10.0, kapf=kapf, q=form != 'Pen', blend=blend or ('film' if form == 'L' else 'chi'), ng=min(ngc, 10), ngc=ngc, xb=xb, jp=jp); u = m.solve(eig=n <= 32 and not ret)
    if ret: return m.P
    out(case='film', form=form, blend=blend and blend + str(int(jp)), eigb=m.eigb, R=R, mu0=mu0, gap=gap, n=n, kapf=kapf, ngc=ngc, N=m.nn, P=m.P, res=m.res, Q0=float(m.th[0] @ u), Q1=float(m.th[1] @ u), q=float(u[-1]) if m.nq else None, eig=m.eig, EV=float(u @ (m.V @ u)), EK=float(u @ (m.K @ u)))
def fshift(form, n, kapf=0.0, gap=3.125e-3, npt=17, ngc=10, **kw):
    ts = np.linspace(0, 1, npt); P = np.array([film(form, gap, n, kapf=kapf, R=0.13, x0=0.27 + t / n, ret=True, ngc=ngc, **kw) for t in ts]); r = P - np.polyval(np.polyfit(ts, P, 2), ts); d = abs(np.diff(P))
    out(case='fshift', form=form, n=n, gap=gap, kapf=kapf, Pmean=P.mean(), ripple=abs(r).max() / P.mean(), maxmed=d.max() / np.median(d), P=P.tolist())
if __name__ == '__main__':
    a = sys.argv[1:]; W = [v for v in a if v[:4] == 'wide']; a = [v for v in a if v[:4] != 'wide']; wb = dict(blend='wide', jp=2.0 if W[0] == 'wide2' else 1.0) if W else {}; c = a[0]; ns = [int(v) for v in a[-1].split(',')]
    for n in ns:
        if c == 'a1': fa1(a[1], float(a[2]), float(a[3]), a[4], n, **wb)
        if c == 'shift': shift(a[1], n, int(a[2]), float(a[3]), **wb)
        if c == 'event': event(a[1], n, **wb)
        if c == 'fshift': fshift(a[1], n, kapf=float(a[2]), ngc=int(a[3]) if len(a) > 4 else 10, **wb)
        if c == 'film3': film(a[1], float(a[2]), n, kapf=float(a[3]), ngc=int(a[4]), R=0.13, x0=0.27, mu0=float(a[5]), **wb)
        if c == 'film2': film(a[1], float(a[2]), n, kapf=float(a[3]), ngc=int(a[4]), R=0.17, x0=0.33, mu0=float(a[5]), **wb)
        if c == 'film': film(a[1], float(a[2]), n, kapf=float(a[3]), ngc=int(a[4]), **wb)
