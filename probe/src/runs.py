import sys, json
from exp import *
from node import run as noderun
import exp
job = sys.argv[1]; A = sys.argv[2:]
cmpr = lambda s, r: float(np.abs(s - r).max())


def reference(case, soft, spin, t, npts, dt, el=False, law='N'):
    """places on npts+1 equal times; two time steps, largest difference of the measure = its own error"""
    B, X, T, part, soft, aux = setup(case, soft, 'T' if case in 'cd' else 'M', law, 0.1, spin, el=el); x, v = B.world(); R = []
    for h in (dt, dt / 2):
        ev = int(np.ceil(t / npts / h)); xs, en = verlet(X, T, part, soft, x, v, t / npts / ev, npts * ev, ev); R.append((np.array([meas(case, y, aux) for y in xs]), xs, en))
    out(job='ref', case=case, soft=soft, spin=spin, el=el, own=cmpr(R[0][0], R[1][0]), ownx=cmpr(R[0][1], R[1][1]), size=np.abs(R[1][0] - R[1][0][0]).max(), edrift=float(np.ptp(R[1][2]) / R[1][2][0]))
    return R[1][0], R[1][1]


if job == 'a':                                          # transient and steady shape
    el = A[0] == 'ell'
    t = 6.4; ref, xs = reference('a', [1.0], 0.5, t, 16, 0.005, el)
    for law, cor in (('N', True), ('F', True), ('N', False)):
        for dt in (0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625):
            B, X, T, part, soft, aux = setup('a', [1.0], 'M', law, dt, 0.5, el=el, cor=cor); n = round(t / dt); r, ms = go(B, 'a', aux, n, n // 16, n // 4)
            out(job='a', el=el, law=law, cor=cor, dt=dt, err=cmpr(ms, ref), errx=float(np.abs(B.world()[0] - xs[-1]).max()), **r)
    for law in 'NF':
        for dt in (0.8, 0.2, 0.05):
            B, X, T, part, soft, aux = setup('a', [1.0], 'M', law, dt, 0.5, el=el); B.set(0.5 * jr(B.X)); B.dt = 1.0
            for i in range(200):
                q = B.step(relax=True)
                if np.abs(q).max() < 1e-15: break
            B.dt = dt; r0 = B.r.copy(); r, ms = go(B, 'a', aux, 100); out(job='steady', el=el, law=law, dt=dt, relaxsteps=i, stretch=np.abs(r0 - B.X).max(), move=np.abs(B.r - r0).max(), **r)
if job == 'spin':                                       # one turn at 60 steps: control and the rigid limit
    for el in (False, True):
        X, T, ring, rim = disc(6, 1.0, 0.6 if el else 1.0); X = X; dt = 2 * np.pi / 0.5 / 60
        for s in (1.0, 1e-2, 1e-4, 1e-6): L, bad = noderun(X, T, s, 0.5, dt, 60); out(job='node', el=el, soft=s, kept=L[-1] / L[0], bad=bad)
        base = None
        for f in ('M', 'T'):
            for s in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0):
                B, X1, T1, part, soft, aux = setup('a', [s], f, 'N', dt, 0.5, el=el); B.set(0.5 * jr(B.X)); r, ms = go(B, 'a', aux, 60, 1, 20)
                if s == 0: base = B.angle
                out(job='spin', form=f, el=el, soft=s, turnerr=B.angle / (2 * np.pi) - 1, dbase=B.angle - base, **r)
if job == 'b':                                          # python runs.py b LAW RATIO
    law, ra = A[0], float(A[1]); X, T, col, ny = bar(1.0, 0.05, 40, 2); w = om1(X, T)[0]; spin = ra * w[3]; Tt = 2 * np.pi / spin
    out(job='om', om=w)
    ref = reference('b', [1.0], spin, 2 * Tt, 120, 0.002)[0] if law != 'lin' else None
    for spt, turns in ((60, 20), (240, 20), (960, 20), (3840, 4)):
        B, X, T, part, soft, aux = setup('b', [1.0], 'M', law, Tt / spt, spin); n = spt * turns; r, ms = go(B, 'b', aux, n, spt // 60, n // 4)
        d = dict(peakturn=[float(np.abs(ms[60 * i:60 * i + 61]).max()) if len(ms) > 60 * i else -1 for i in range(turns)])
        if ref is not None: d.update(peak1=np.abs(ms[:61]).max() / np.abs(ref[:61]).max(), rms2=np.sqrt(((ms[:121] - ref[:121]) ** 2).mean() / (ref ** 2).mean()))
        out(job='b', law=law, ratio=ra, spt=spt, dt=Tt / spt, **d, **r)
if job == 'bs':                                         # softness over 6 decades at the spin 2 om1 of softness 1
    X, T, col, ny = bar(1.0, 0.05, 40, 2); w = om1(X, T)[0]; spin = 2 * w[3]; Tt = 2 * np.pi / spin
    for spt in (60, 960):
        base = None
        for s in (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            B, X, T, part, soft, aux = setup('b', [s], 'M', A[0], Tt / spt, spin); B.set(spin * jr(B.r) + 0.05 * B.w1 * B.V * (s > 0)); r, ms = go(B, 'b', aux, 3 * spt, spt // 60, spt)
            if s == 0: base = B.angle
            out(job='bs', law=A[0], soft=s, spt=spt, peak=np.abs(ms).max(), dangle=B.angle - base, **r)
if job in 'cd' and len(job) == 1:                       # python runs.py c FORM ratio[,ratio] [ref]
    form = A[0]; t = 1.2 if job == 'c' else 19.2; spin = 0.5 if job == 'c' else 0.3; dts = (0.05, 0.025, 0.0125, 0.00625, 0.003125) if job == 'c' else (0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625)
    for ra in [float(u) for u in A[1].split(',')]:
        ref = None
        if len(A) > 2: h = (0.004 if job == 'c' else 0.008) * (max(ra, 1e-4) ** .5 if ra > 0 else 1); ref, xs = reference(job, [1.0, ra], spin, t, 24, h); out(job='reftrace', case=job, ratio=ra, ms=ref)
        for dt in dts:
            for arm, ps in (('mid', 60), ('mid', 1), ('start', 1)) if form[0] == 'T' else (('mid', 60),):
                B, X, T, part, soft, aux = setup(job, [1.0, ra], form[0], 'N' if len(form) == 1 else form[1:], dt, spin, arm, ps); n = round(t / dt); ev = n // 24 if n % 24 == 0 else 1
                if n % 24: B.dt = t / (24 * max(n // 24, 1)); n = 24 * max(n // 24, 1); ev = n // 24
                r, ms = go(B, job, aux, n, ev, max(n // 4, 1)); d = {}
                if ref is not None and len(ms) == len(ref): d = dict(err=cmpr(ms, ref), errx=float(np.abs(B.world()[0] - xs[-1]).max()))
                out(job=job, form=form, ratio=ra, dt=B.dt, arm=arm, npass=ps, size=np.abs(ms - ms[0]).max(), end=ms[-1], ms=ms if arm == 'mid' and ps == 60 else 0, **d, **r)
if job == 'lim':                                        # everything stiff together: the exact rigid limit; and float32
    case = A[0]; spin = 0.5 if case == 'c' else 0.3; base = {}
    for ra in (0.0, 1e-3, 1.0):
        for s in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0):
            K = {}
            for ty in (np.float64, np.float32):
                B, X, T, part, soft, aux = setup(case, [s, s * ra], 'T', 'N', 0.1, spin, dtype=ty); r, ms = go(B, case, aux, 100, 10, 50); K[ty] = (B.strains(), B.world()[0])
                if s == 0: base[ty] = B.angle
                b = B.rate(); d = {}
                if ty is np.float32:
                    q = K[np.float64]; d = dict(posediff=float(np.abs(q[1] - K[ty][1]).max()), straindiff=float(np.abs(q[0] - K[ty][0]).max() / max(np.abs(q[0]).max(), 1e-300)))
                out(job='lim', case=case, ratio=ra, soft=s, ty=ty.__name__, angle=B.angle, dangle=B.angle - base[ty], shaperate=float(np.abs(b).max()), rigiderr=B.angle / (spin * 10) - 1 if s == 0 else 0, **d, **r)
if job == 'ds':                                         # weak joint, fast parts: where the arm at the start could raise the energy
    for sj, w in ((30.0, 0.3), (100.0, 0.3), (100.0, 0.6)):
        for dt in (0.2, 0.1, 0.05, 0.025):
            for arm, ps in (('mid', 60), ('mid', 1), ('start', 1)):
                B, X, T, part, soft, aux = setup('d', [sj, 0.0], 'T', 'N', dt, 0.3, arm, ps); v = 0 * X + 0.3 * jr(X)
                for c, sg in zip(B.kids, (-1, 1)): v[c['nd']] = v[c['nd']] + sg * w * jr(X[c['nd']] - c['C'])
                B.set(v); r, ms = go(B, 'd', aux, round(3 / dt)); out(job='ds', soft=sj, spin=w, dt=dt, arm=arm, npass=ps, size=np.abs(ms - ms[0]).max(), **r)
if job == 'ten':                                        # weak joint under tension longer than the arm, parts turning fast: a rise is possible with the arm at the start
    for sj, st, w in ((1e3, 1.2, 2.0), (1e3, 2.0, 2.0), (1e2, 2.0, 2.0)):
        for dt in (0.1, 0.05, 0.025, 0.0125):
            for arm, ps in (('mid', 60), ('mid', 1), ('start', 1)):
                B, X, T, part, soft, aux = setup('d', [sj, 0.0], 'T', 'N', dt, 0.0, arm, ps); s0 = B.s0
                for c, sg in zip(B.kids, (-1, 1)): c['d'] = np.array([sg * st / s0, 0.0])
                B.y[B.free, 0] = X[B.free, 0] / 0.5 * st / s0; B.place(); v = 0 * X
                for c, sg in zip(B.kids, (-1, 1)): v[c['nd']] = sg * w * jr(X[c['nd']] - c['C'])
                B.set(v); r, ms = go(B, 'd', aux, round(1.2 / dt)); out(job='ten', soft=sj, stretch=st, dt=dt, arm=arm, npass=ps, size=np.abs(ms - ms[0]).max(), **r)
if job == 'k':                                          # nearly incompressible rod: majorant against the true energy
    exp.KB = float(A[0]); X, T, col, ny = bar(1.0, 0.05, 40, 2); w = om1(X, T, exp.KB)[0]; spin = 1.2 * w[3]; Tt = 2 * np.pi / spin
    for spt in (240, 960, 3840):
        m = {}
        for law in 'XNF':
            B, X, T, part, soft, aux = setup('b', [1.0], 'M', law, Tt / spt, spin); r, ms = go(B, 'b', aux, 2 * spt, spt // 60, spt); m[law] = ms
            out(job='k', bulk=exp.KB, om=w[3], law=law, spt=spt, dt=Tt / spt, size=np.abs(ms).max(), err=float(np.abs(ms[:len(m['X'])] - m['X'][:len(ms)]).max() / np.abs(m['X']).max()), **r)
