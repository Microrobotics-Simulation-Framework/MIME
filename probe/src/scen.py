"""scenarios: tg (moving vortex, exact answer), stop, rest, drag, wall, two, ang"""
import sys, json, time
from tri import *
from lev import Lev as Rig
def norms(r): return np.array(r.log)
def summ(r):
    L = np.array(r.log); g = lambda q: L[:, COL.index(q)]
    return dict(lv=np.array(getattr(r, 'lv', [[0.]*4])).max(0).tolist(), rawmax=float(g('raw').max()), nraw=int((g('raw') > 1e-10).sum()), plainmax=float(g('rawplain').max()), detmin=float(g('detmin').min()), ninv=int(g('ninv').sum()), lost=float(g('lost2').max()), res=float(g('res').max()), minfrac=float(g('minfrac').min()), scale=[float(np.nanmin(g('scale'))), float(np.nanmax(g('scale')))], steps=len(L), nan=int(np.isnan(g('scale')).sum()))
def tg(c):
    """vortex array of amplitude 1 carried at speed V along the angle ang; error in L2 against the exact flow at time T"""
    n = c['n']; dt = c['T']/c['ns']; Vx = c['V']*np.cos(c['ang']); Vy = c['V']*np.sin(c['ang']); k = 2*np.pi; nu = c['nu']
    r = Rig(n, nu, np.zeros((0, 6)), np.zeros(0), dt, (True, True), share=c['share'], m=c['m'], close=c['close']); r.vk = c['vk']
    x, y = np.meshgrid(np.arange(r.NX)*r.h/2, np.arange(r.NY)*r.h/2, indexing='ij'); c1, px, py, w = r.pts(r.b)
    def ex(X, Y, t): a = np.exp(-2*nu*k*k*t); X = X-Vx*t; Y = Y-Vy*t; return Vx-a*np.cos(k*X)*np.sin(k*Y), Vy+a*np.sin(k*X)*np.cos(k*Y)
    M, K, _, B = r.build(r.b); r.tc = 0.
    def load(t):
        U, V = ex(px, py, t); i = c1//r.ny; j = c1 % r.ny; a1 = np.empty((3, len(w))); a2 = np.empty((3, len(w))); a = px/r.h-i; b = py/r.h-j
        Na = np.stack([(1-a)*(1-2*a), 4*a*(1-a), a*(2*a-1)]); Nb = np.stack([(1-b)*(1-2*b), 4*b*(1-b), b*(2*b-1)]); F = np.zeros((2, r.NX, r.NY))
        for p in range(3):
            for q in range(3):
                I = (2*i+p) % r.NX; J = (2*j+q) % r.NY; np.add.at(F[0], (I, J), w*Na[p]*Nb[q]*U); np.add.at(F[1], (I, J), w*Na[p]*Nb[q]*V)
        return np.concatenate([F[0].ravel(), F[1].ravel()]), (w*(U*U+V*V)).sum()
    f0, _ = load(0.); r.u, _ = r.solve(M, B, f0, r.fixed()); r.done(); E = []; bg = Vx*r.unit(0, r.b)+Vy*r.unit(1, r.b); fb = None
    for q in range(c['ns']):
        r.step(c['rule'])
        d = r.u-bg; e = d@(M@d)
        if not e < 50: return dict(err='blow', step=q, **summ(r))
    f, ee = load(c['T']); d = r.u-bg; g = f-M@bg; am = np.exp(-2*nu*k*k*c['T']); amp = (d@g)/(.5*am*am)  # share of the exact shape kept, .5 = its square norm
    err = np.sqrt(max(0., r.u@(M@r.u)-2*r.u@f+ee)/(.5*am*am)); return dict(err2=float(err), amp=float(amp), E=float((d@(M@d))/(.5*am*am)), **summ(r))
def mk(c, bod, **kw):
    return Rig(c['n'], c['nu'], bod, c['rho'], c['dt'], share=c['share'], m=c['m'], close=c['close'], **kw)
def stop(c):
    """turning ellipse, axis held; at time .5 turn the turning is stopped at once. Impulse of the fluid torque after the stop, and fluid energy at the end"""
    c['dt'] = 2*np.pi/c['spt']; r = mk(c, [[.5, .5, 0., .2, .12, .2]], hold=[[0., 0., None]]); r.start([[0, 0, 1.]]); ns = c['spt']//2
    for _ in range(ns): r.step(c['rule'])
    w0 = r.V[0, 2]; r.hold = [[0., 0., 0.]]; J = []; E = []
    for _ in range(ns): r.step(c['rule']); J.append(r.force[0, 2]*r.dt); E.append(r.log[-1][COL.index('E1c')])
    q = max(1, ns//5); return dict(w0=float(w0), J=float(np.sum(J)), Jlate=float(np.sum(J[q:])), Jfirst=float(np.sum(J[:q])), E=float(E[-1]), Emax=float(max(E)), **summ(r))
def rest(c):
    """from rest, constant torque and side force on a free ellipse; speeds after one time unit x 3"""
    c['dt'] = 3./c['ns']; r = mk(c, [[.45, .5, 0., .2, .12, .19]]); r.start([[0, 0, 0.]]); r.f[:] = r.Mb*np.array([[.05, .0, .33]])
    for _ in range(c['ns']): r.step(c['rule'])
    return dict(V=r.V[0].tolist(), pos=r.b[0, :3].tolist(), E=float(r.log[-1][COL.index('E1c')]), **summ(r))
def drag(c):
    """held disc in a channel, periodic along x, side walls and fluid moving at speed 1; ReC = speed x (1/24) / viscosity; mean force over the last quarter"""
    c['nu'] = 1/24/c['ReC']; c['dt'] = c['co']/c['n']; r = mk(c, [[.5, .5, 0., .15, .15, .2]], per=(True, False), hold=[[0., 0., 0.]], wallU=(1., 0.)); r.start([[0, 0, 0.]], (1., 0.)); ns = int(round(c['T']/c['dt'])); F = []
    for _ in range(ns):
        r.step(c['rule']); F.append(-r.force[0].copy())
        if not r.log[-1][COL.index('E1c')] < 50: return dict(err='blow', **summ(r))
    F = np.array(F); q = ns//4; return dict(F=F[-q:].mean(0).tolist(), Fall=F[ns//8:].mean(0).tolist(), last=F[-1].tolist(), E=float(r.log[-1][COL.index('E1c')]), **summ(r))
def wall(c):
    """disc driven along a wall at speed .15 with a gap of g cells; force"""
    c['dt'] = 2*np.pi/c['spt']; g = c['g']/c['n']; r = mk(c, [[.5, .15+g, 0., .15, .15, min(.2, .98*g)]], per=(True, False), hold=[[c['V'], 0., None]]); r.start([[c['V'], 0, 0.]]); F = []
    for _ in range(c['spt']): r.step(c['rule']); F.append(-r.force[0].copy())
    F = np.array(F); return dict(F=F[-15:].mean(0).tolist(), jit=float(np.abs(np.diff(F[-30:, 0])).max()), W=float(r.V[0, 2]), **summ(r))
def two(c):
    """two discs driven at each other until the gap is c['g'] cells"""
    c['dt'] = 2*np.pi/c['spt']; h = 1/c['n']; A = .11; g1 = c['g']*h; V = .05; T = 3*2*np.pi/5; g0 = g1+2*V*T; x0 = .5-A-g0/2; D = min(.1, .49*g1); r = Rig(c['n'], c['nu'], [[x0, .5, 0, A, A, D], [1-x0, .5, 0, A, A, D]], c['rho'], c['dt'], share=c['share'], m=c['m'], close=c['close'], hold=[[V, 0., None], [-V, 0., None]])
    r.start([[V, 0, 1.], [-V, 0, 1.]]); F = []; ns = int(round(T/c['dt']))
    for k in range(ns):
        gap = r.b[1, 0]-r.b[0, 0]-2*A; r.b[:, 5] = r.b[:, 5]  # width of the lift is fixed below by the smallest gap of the run
        r.step(c['rule']); F.append(r.force[0].copy())
    F = np.array(F); return dict(gap=float((r.b[1, 0]-r.b[0, 0]-2*A)/h), F=F[-5:, 0].tolist(), W=r.V[:, 2].tolist(), **summ(r))
def ang(c):
    """open outer edge: total angular momentum about the corner, a step at a time"""
    c['dt'] = 2*np.pi/c['spt']; A, B = c['A'], c['B']; r = mk(c, [[.5, .5, .3, A, B, .2]], free=True); r.start([[c['V'], 0, 1.]]); e = r.unit(2, r.b); ex = r.unit(0, r.b); M = r.build(r.b)[0]; L = [e@(M@r.u)]; P = [ex@(M@r.u)]; I = r.Mb[0, 2]
    for _ in range(c['ns']): r.step(c['rule']); M = r.build(r.b)[0]; L.append(r.unit(2, r.b)@(M@r.u)); P.append(r.unit(0, r.b)@(M@r.u))
    return dict(dL=float(np.abs(np.diff(L)).max()/I), dP=float(np.abs(np.diff(P)).max()/I), Lrel=float(L[-1]/L[0]-1), **summ(r))
def kol(c):
    """two opposite streams, u = V sin(2 pi y), plus a random 1e-6: energy of the cross-stream part, step by step. c: cells travelled a step at the peak"""
    n = c['n']; h = 1./n; dt = .1; V = c['co']*h/dt; r = Rig(n, c['b']*h*h/dt, np.zeros((0, 6)), np.zeros(0), dt, (True, True), share=c['share'], m=c['m']); M, K, _, B = r.build(r.b); r.tc = 0.; k = r.nu_n
    g, _ = r.solve(M+1e-2*h*h*K/r.nu, B, np.random.default_rng(0).standard_normal(r.nd)*M.diagonal(), r.fixed()); r.done(); g *= 1e-6*V/np.sqrt(g@(M@g)); y = np.arange(r.NY)*h/2; u = np.zeros(r.nd); u[:k] = np.tile(V*np.sin(2*np.pi*y), r.NX); r.u = u+g; E = []
    for _ in range(c['ns']):
        w = r.u[k:2*k]; E.append(float(w@(M[k:2*k, k:2*k]@w))/V**2)
        if not E[-1] < 1e-2: break
        r.step(c['rule'])
    return dict(E=E[::max(1, len(E)//12)], last=E[-1], **summ(r))
if __name__ == '__main__':
    D = dict(n=24, nu=4.5e-4, spt=60, ns=60, share=.1, m=2, close='none', rule='FP', vk=0, V=.15, ang=.35, T=2., rho=10., co=.4, g=1., A=.15, B=.15, ReC=1., b=.007)
    for a in sys.argv[3:]:
        c = dict(D)
        for kv in a.split(','):
            if not kv or kv == '-': continue
            k, v = kv.split('=')
            try: v = int(v)
            except ValueError:
                try: v = float(v)
                except ValueError: pass
            c[k] = v
        t = time.time()
        try: o = globals()[sys.argv[2]](c)
        except Exception as e: o = dict(err=repr(e))
        o['cfg'] = c; o['case'] = sys.argv[2]; o['sec'] = time.time()-t; s = json.dumps(o); open(sys.argv[1], 'a').write(s+'\n'); print(s[:700], flush=True)
