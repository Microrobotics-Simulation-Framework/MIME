"""arms.  python run.py CASE ARGS...  -> one JSON line a solve on stdout."""
import sys, json, time, numpy as np, av

def out(**k): print(json.dumps(k), flush=True)
def fA(x, y): return (-20 * np.sin(4 * x + .3) * np.sin(3 * y + .5) - 2 * (y - .5), 15 * np.cos(4 * x + .3) * np.cos(3 * y + .5) + 2 * (x - .5))
def fR(x, y):
    dx, dy = x - 0.47, y - 0.53; e = np.exp(-(dx * dx + dy * dy) / (2 * 0.1 ** 2)); return (-30 * dx * e, -30 * dy * e)   # a radial pinch on the disc
SMP = [(0.1, 0.1), (0.5, 0.9), (0.9, 0.3), (0.52, 0.2), (0.15, 0.8)]
def pq_for(n): return dict(ngs=6) if n >= 96 else {}

def a1(shape, kap, form, ns, pq2=False, kapf=1e7):
    """interface order: one region, same density and viscosity as the fluid, volume stiffness kap; smooth load."""
    for n in ns:
        if shape in ('disc', 'discR'): reg = [av.region((0.47, 0.53), 0.2, kap=kap)]
        else: reg = [av.region((0.47, 0.53), 0.25, 0.13, 0.5, kap=kap)]
        pq = dict(ngs=12, ngt=6, smul=2) if pq2 else pq_for(n)
        m = av.Model(n, form, reg, rho=10.0, pq=pq, ngb=8 if pq2 else 6, kapf=kapf); l = m.load(fR if shape == 'discR' else fA); u, res = m.solve(l, eig=(n <= 32))
        out(case='a1', shape=shape, kap=kap, form=form, n=n, pq2=pq2, kapf=kapf if form == 'Pen' else None, N=m.N, P=float(l @ u), res=res,
            Q=float(m.th[0] @ u), smp=m.sample(u, SMP).ravel().tolist(),
            EK=float(u @ (m.K @ u)), EV=float(u @ (m.V @ u)), EM=float(u @ (m.M @ u)), eig=m.eig)

def fP(cx, cy, R=0.2):
    sg = 0.5 * R; a = 0.5 * R; g = lambda x, y, x0, y0: np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sg * sg))
    return lambda x, y: (-g(x, y, cx + a, cy + 0.2 * R) + g(x, y, cx - a, cy), 0.3 * g(x, y, cx + a, cy + 0.2 * R))

def ripple(form, n, kap=1.0, npt=17):
    """the disc and a pinch that rides on it are shifted through one cell: what part of P follows the lattice?"""
    ts = np.linspace(0, 1, npt); P = []
    for t in ts:
        cx, cy = 0.47 + t / n, 0.53; m = av.Model(n, form, [av.region((cx, cy), 0.2, kap=kap)], rho=10.0); l = m.load(fP(cx, cy)); u, res = m.solve(l); P.append(float(l @ u))
    P = np.array(P); c = np.polyfit(ts, P, 2); rs = P - np.polyval(c, ts)
    out(case='ripple', form=form, n=n, kap=kap, P=P.tolist(), Pmean=float(P.mean()), ripple_rel=float(abs(rs).max() / P.mean()), trend_rel=float((P[-1] - P[0]) / P.mean()))

def a0(ns):
    """closed box, one region with a uniform inner pressure: nothing can move."""
    for n in ns:
        for form in ('T', 'Pen'):
            m = av.Model(n, form, [av.region((0.47, 0.53), 0.2, kap=1.0, p0=1.0)], rho=10.0); u, res = m.solve(m.lp0)
            out(case='a0', form=form, n=n, P=float(m.lp0 @ u), umax=float(abs(m.sample(u, SMP)).max()), Q=float(m.th[0] @ u), lnorm=float(abs(m.lp0).max()))

C2 = [(0.3, 0.5), (0.7, 0.46)]
def regs2(kap, R2=0.12, p0=1.0): return [av.region(C2[0], 0.15, kap=kap, p0=p0), av.region(C2[1], R2, kap=kap)]
def qspec(var, R2):
    R = (0.15, R2)
    if var == 'U': return dict(pts=C2, aa=[0.8 * R[0], 0.8 * R[1]], unif=True)
    if var == 'B': return dict(pts=C2, aa=[0.8 * R[0], 0.8 * R[1]])
    if var == 'O': return dict(pts=[(C2[k][0] + 0.3 * R[k] * 0.6, C2[k][1] + 0.3 * R[k] * 0.8) for k in (0, 1)], aa=[0.5 * R[0], 0.5 * R[1]])
    if var == 'Nn': return dict(pts=C2, aa=[0.25 * R[0], 0.25 * R[1]])
    if var == 'Wl': return dict(pts=[(C2[0][0] + 0.5 * R[0], C2[0][1]), C2[1]], aa=[0.8 * R[0], 0.8 * R[1]])   # planted: leaks out of region 0
    return None

def a2(var, kap, R2, ns, kapf=1e7, form=None):
    """two regions in a closed box; region 0 has an inner pressure; volume passes to region 1."""
    for n in ns:
        form_ = form or ('Pen' if var == 'Pen' else 'T')
        m = av.Model(n, form_, regs2(kap, R2), rho=10.0, q=qspec(var, R2), kapf=kapf, pq=pq_for(n)); l = m.lp0; u, res = m.solve(l)
        out(case='a2', var=var, form=form_, kap=kap, R2=R2, n=n, kapf=kapf if var == 'Pen' else None, N=m.N, P=float(l @ u), res=res,
            Q0=float(m.th[0] @ u), Q1=float(m.th[1] @ u), q=float(u[-1]) if m.nq is not None else None,
            smp=m.sample(u, SMP).ravel().tolist(), EK=float(u @ (m.K @ u)), EV=float(u @ (m.V @ u)), EM=float(u @ (m.M @ u)))

def film(mur, gap, ns):
    # gap = 0.35 puts the drop at the middle of the box: no film (the control for the film's own share)
    """a viscous dense drop (lattice region, psi only) above the bottom wall, gravity on it; gap in absolute units."""
    for n in ns:
        reg = [av.region((0.5, 0.15 + gap), 0.15, rho=1.0, mu=mur, grav=(0.0, -1.0))]
        m = av.Model(n, 'N', reg, rho=0.1, pq=dict(ngs=6) if n >= 64 else {}); l = m.lgrav; u, res = m.solve(l)
        out(case='film', mur=mur, gap=gap, n=n, gap_cells=gap * n, P=float(l @ u), res=res)

def march(var, n, kap, steps=200, dt=0.02):
    """200 steps, fixed geometry, linear storage: volume passes between two regions; energy ledger at one time level."""
    m = av.Model(n, 'T', regs2(kap), rho=1.0, q=qspec(var, 0.12)); A = (m.M / dt + m.V + dt * m.K).tocsr()
    keep = m.keepmask(A); ix = np.flatnonzero(keep); import scipy.sparse.linalg as spl
    M, V, K = [X.tocsr()[ix][:, ix] for X in (m.M, m.V, m.K)]; lp = m.lp0[ix]; th0 = m.th[0][ix]
    for ctl in (False, True):
        H = (M / dt + V + (0 if ctl else dt) * K).tocsc(); lu = spl.splu(H); u = np.zeros(len(ix)); d = np.zeros(len(ix)); E = []; vol = []
        for k in range(steps):
            u = lu.solve((lp if k < 20 else 0) + M @ u / dt - K @ d); d = d + dt * u
            E.append(0.5 * u @ (M @ u) + 0.5 * d @ (K @ d)); vol.append(float(th0 @ d))
            if not np.isfinite(E[-1]) or E[-1] > 1e30: break
        E = np.array(E); blew = len(E) < steps; de = np.diff(E[19:]) if not blew else np.array([np.inf])
        out(case='march', var=var, n=n, kap=kap, control=ctl, steps=len(E), blew_up=blew, ups=int((de > 0).sum()), max_up_rel=float(max(de.max(), 0) / E[min(19, len(E) - 1)]),
            E20=float(E[min(19, len(E) - 1)]), Eend=float(E[-1]), vol_max_over_area=float(np.max(np.abs(vol)) / (np.pi * 0.15 ** 2)), vol_end=vol[-1])

if __name__ == '__main__':
    a = sys.argv[1:]; c = a[0]; ns = lambda s: [int(v) for v in s.split(',')]
    if c == 'a1': a1(a[1], float(a[2]), a[3], ns(a[4]), pq2=(len(a) > 5 and a[5] == 'pq2'), kapf=float(a[5]) if (len(a) > 5 and a[5] != 'pq2') else 1e7)
    elif c == 'a0': a0(ns(a[1]))
    elif c == 'ripple': ripple(a[1], int(a[2]))
    elif c == 'a2': a2(a[1], float(a[2]), float(a[3]), ns(a[4]), kapf=float(a[5]) if len(a) > 5 else 1e7)
    elif c == 'film': film(float(a[1]), float(a[2]), ns(a[3]))
    elif c == 'march': march(a[1], int(a[2]), float(a[3]))
    elif c == 'smoke':
        t = time.time(); a1('disc', 1.0, 'N', [8]); a1('disc', 1.0, 'T', [8]); a1('ell', 1.0, 'V', [8]); a1('disc', 1.0, 'Pen', [8]); a0([8])
        for v in ('U', 'B', 'O', 'Nn', 'Wl', 'T0', 'Pen'): a2(v, 100.0, 0.12, [8])
        film(100.0, 0.03, [8]); march('U', 8, 100.0, steps=40); out(seconds=time.time() - t)
