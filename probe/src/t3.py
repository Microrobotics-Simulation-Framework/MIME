"""python t3.py strip WAVE Z STEPS_PER_WAVE [TILT] [euler]: pulse of one smooth wave, WAVE cells long, down a turned strip whose far half is another stuff (same sound speed c = 1, impedance ratio Z). Exact answer: one-dimensional.
python t3.py body WAVE Z STEPS: tilted box of impedance ratio Z in the strip against a fitted mesh; mean push handed to a flow as a named force"""
import sys, json, time, math, numpy as np, scipy.linalg as sl, mscene as ms, core
from core import Field
from core.outline import cr
from laws.sound import Squeeze, Rush
from laws.given import Given
from laws.viscosity import Viscosity
HELP = float(([a[5:] for a in sys.argv if a[:5] == 'help='] or ['1e-10'])[0]); kind = sys.argv[1]; wave, Z, per = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); tilt = float(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5][0] in '0.' else .35; euler = 'euler' in sys.argv; t0 = time.time(); L, B = (40., 4.) if kind == 'strip' else (30., 4.); step = wave/per; shift = np.array([.37, .21]); T = lambda P: ms.rot(np.asarray(P, float), tilt)+shift; ax = ms.rot([[1., 0.]], tilt)[0]
room = T([[0, 0], [L, 0], [L, B], [0, B]]); x1 = L/2; far = T([[x1, 0], [L, 0], [L, B], [x1, B]]) if kind == 'strip' else T(ms.bar(17., 1.8, 3., 1.6, .5)); K = [1., Z]; D = [1., Z]            # c^2 = K / density = 1, impedance = sqrt(K density) = Z
r3 = lambda a: [float('%.4g' % v) for v in np.ravel(a)]
pulse = lambda s: np.where((s > 0) & (s < 1), .5*(1-np.cos(2*np.pi*s)), 0.); S0 = 3.                      # one smooth hump, tail at S0 at time 0
class March:
    """same functions every step: two matrices, one factor"""
    def __init__(m, polys, laws, probes, h=1.):
        sc = dict(room=room, polys=polys, laws=laws, fields=[Field('p', 'plain', ('start',))], rate=1/step); m.sp = s = core.Space(sc, h); s.build(); a = core.solve.Answer(s, np.zeros((s.N, 1)), np.zeros((s.N, 1)), {}) if False else None
        s.now = s.K; m.a = type('A', (), {})(); from core.solve import Answer; m.a = Answer(s, np.zeros((s.N, 1)), np.zeros((s.N, 1)), {}); m.M = sum(m.a.rows(l) for L_ in laws for l in L_ if isinstance(l, Squeeze)); m.A = sum(m.a.rows(l) for L_ in laws for l in L_ if isinstance(l, Rush))*4/step**2; m.probes = probes
        m.R = np.column_stack([]) if False else m.read(probes)
    def read(m, X, what='value', r=None):
        """matrix: numbers -> field at points"""
        s = m.sp; out = np.zeros((len(X), s.N) if what == 'value' else (2, len(X), s.N)); R = s.G.where(X) if r is None else np.full(len(X), r)
        for k in range(s.nb+1):
            j = np.flatnonzero(R == k)
            for p, B_ in (s.cells(X[j], k) if len(j) else ()):
                ix, v, G = B_['p']; i = ix < s.N; A = v if what == 'value' else G; out[..., np.ix_(j[p], ix[i])[0], np.ix_(j[p], ix[i])[1]] = A[..., i]
        return out
    def fit(m, f):
        """least-squares start in the mass of the squeeze law"""
        s = m.sp; b = np.zeros(s.N); laws = m.sp.laws
        for r in range(s.nb+1):
            X, W = s.points(r); y = f(X)
            for p, B_ in s.cells(X, r): ix, v, _ = B_['p']; b[ix] += v.T@(W[p]*y[p])/K[r]
        return s.factor(m.M)(b[:, None], np.zeros(s.N), np.zeros(1))[:, 0]
    def run(m, p, q, n, rec=None):
        s = m.sp; tot = m.M+(step**2/4 if not euler else step**2)*m.A; more = HELP*np.diag(tot); tot = tot+np.diag(more); go = s.factor(tot); M = m.M+np.diag(more+s.helper*np.diag(tot)); O = []; E = []; z0 = np.zeros(s.N)
        for i in range(n+1):
            E.append(.5*(p@(M@p)+q@(m.A@q))); O.append(m.R@p)
            if rec: rec(i, p, q)
            if i == n: break
            if euler: p = go((M@p-step*(m.A@q))[:, None], z0, np.zeros(1))[:, 0]; q = q+step*p
            else: b = M@p-step/2*(m.A@q); u = go(b[:, None], z0, np.zeros(1))[:, 0]; p, q = 2*u-p, q+step*u
        return np.array(O), np.array(E)
def start(X): s = (X-shift)@ax; return pulse((s-S0)/wave)
def startq(X):
    """for a wave to the right p = f(s - t): q = its sum over time up to now = area of the pulse still ahead of ... : q(s) = F(inf) - F(s)"""
    y = np.clip(((X-shift)@ax-S0)/wave, 0, 1); return -wave*(.5*(y-np.sin(2*np.pi*y)/(2*np.pi)))+wave*.5
laws = [[Squeeze(k), Rush(d)] for k, d in zip(K, D)]
if kind == 'strip':
    s = np.linspace(.13, L-.13, 160); w = np.array([.37, 1.9, 3.31]); P = T(np.stack(np.meshgrid(s, w, indexing='ij'), 2).reshape(-1, 2)); m = March([far], laws, P); p, q = m.fit(start), m.fit(startq); n = int(round((x1-S0-wave/2+wave*.5+wave+1.)/step)); n = int(round((x1-S0+.5*wave)/step)); hit = x1-S0-wave; O, E = m.run(p, q, n); O = O.reshape(n+1, len(s), len(w)); t = step*np.arange(n+1); R, Tr = (Z-1)/(Z+1), 2*Z/(Z+1)
    f = lambda y: pulse((y-S0)/wave); exact = np.where(s < x1, f(s[None]-t[:, None])+R*f(2*x1-s[None]-t[:, None]), Tr*f(s[None]-t[:, None])); err = O-exact[:, :, None]; pre = t < hit-.5
    back = s < x1-.5; last = O[-1].mean(1); y = np.linspace(x1-.5*wave-wave, x1-.5*wave, 400); ref = R*f(2*x1-s-t[-1]); i = back; g = ref[i]; amp = (last[i]@g)/(g@g)*R; d = np.gradient(ref, s)[i]; late = ((last[i]-amp/R*g)@d)/(d@d); fwd = ~back & (s > x1+.5); gt = Tr*f(s-t[-1]); ampT = (last[fwd]@gt[fwd])/(gt[fwd]@gt[fwd])*Tr
    print(json.dumps(dict(kind=kind, helper=HELP, wave=wave, Z=Z, per=per, tilt=tilt, euler=euler, N=m.sp.N, steps=n, R=R, R_found=amp, R_err_of_pulse_pct=100*(amp-R), R_err_of_itself_pct=100*(amp/R-1), T_err_pct=100*(ampT/Tr-1), late_cells=late, late_pct_of_way=100*late/(2*x1-S0-wave/2-(x1)), energy_drift=float(abs(E/E[0]-1).max()), energy_start_err=E[0]/(wave*3/8*B)-1, before_face_err_pct=r3([100*abs(err[pre]).max()]), before_face_echo_pct=r3([100*abs(err[pre][:, :, :][:, s < 1.5]).max()]), behind_pct=r3([100*np.array([abs(O[j][s < S0+t[j]-1.]).max() for j in np.flatnonzero(pre) if (s < S0+t[j]-1.).any()]).max()]), across_pct=r3([100*np.ptp(O, axis=2).max()]), end_err_pct=r3([100*abs(err[-1]).max()]), worst_at=r3([s[abs(err[-1]).max(1).argmax()], w[abs(err[-1]).max(0).argmax()]]), rms_end_pct=r3([100*np.sqrt((err[-1]**2).mean())]), sec=round(time.time()-t0, 1))), flush=True)
if kind == 'body':
    import pref, mref, scipy.sparse as sp, scipy.sparse.linalg as sla, oldscene
    n1 = int(16.5/step)                                                        # books closed before the pulse meets the strip's far end
    P = T([[8., 1.3], [8., 2.7], [23., 1.9]]); n = int(round((17.-S0-wave/2+9.+wave/2)/step)); F_imp = []; rampx = lambda s: np.clip((s-11.)/2, 0, 1)-np.clip((s-21.)/2, 0, 1); dr = lambda s: ((s > 11.) & (s < 13.))*.5-((s > 21.) & (s < 23.))*.5
    m = March([far], laws, P); s = m.sp; p, q = m.fit(start), m.fit(startq); Kk, Dd = np.array(K), np.array(D); acc = dict(stress=[], mom=[], phi=[])
    pts = [(r, X, W) for r in (0, 1) for X, W in [s.points(r)]]
    def rec(i, p, q):
        """axial momentum of the sound p w / K (w = - slope of q), whole and weighed by the ramp, and its flux through the ramp"""
        a = b = c = 0.
        for r, X, W in pts:
            if i not in (0, n1): j_ = dr((X-shift)@ax) != 0; X, W = X[j_], W[j_]          # between start and end only the ramp is needed
            if not len(X): continue
            y = (X-shift)@ax; k = 1/Kk[r]
            for g, B_ in s.cells(X, r):
                ix, v, G = B_['p']; pp = v@p[ix]; w = -(G@q[ix]); wx = w.T@ax; pr = pp*wx*k*W[g]; a += pr.sum(); b += pr@rampx(y[g]); d_ = dr(y[g])
                if d_.any(): c += (W[g]*d_)@(.5*k*pp**2+wx*wx/Dd[r]-.5*(w**2).sum(0)/Dd[r])
        acc['mom'].append(a); acc['phi'].append(b); acc['stress'].append(c)
    O, E = m.run(p, q, n, rec); own = O; mom, phi, st = (np.array(acc[k]) for k in ('mom', 'phi', 'stress')); st = st[:n1+1]; impulse = step*(st.sum()-.5*(st[0]+st[-1]))-(phi[n1]-phi[0]); lost = mom[0]-mom[n1]
    ref = []; scm = dict(room=room.tolist(), open=[], a=0., fluid=ms.mat(), bodies=[dict(poly=far.tolist(), mat=ms.mat())], loads=[], given=[None], drive=[])
    for z in (1., .5):
        me = mref.mesh(scm, z); zero = lambda X, t: np.zeros((len(X), 1)); f = lambda g: (lambda X, t: (g(X)/Kk[t])[:, None]); a = pref.Ref(scm, [0., 0.], 1/Kk, {}, f(start), mesh=me); b = pref.Ref(scm, [0., 0.], 1/Kk, {}, f(startq), mesh=me); A = pref.Ref(scm, 1/Dd, [1e-9, 1e-9], {}, zero, mesh=me).A; M = a.A; k = 2; dt = step/k; lu = sla.splu((M+dt*dt/4*A).tocsc()); u, v = a.U[:, 0], b.U[:, 0]; o = []; 
        for i in range(k*n+1):
            if i % k == 0: a.U = u[:, None]; o.append(a.at(P)[:, 0])
            y = lu.solve(M@u-dt/2*(A@v)); u, v = 2*y-u, v+dt*y
        ref.append(np.array(o))
    e = S0-0.; tt = step*np.arange(n+1); echo = [ref[1][:, 0]-f0 for f0 in [pulse((8.-tt-S0)/wave)]][0]
    dif = [100*abs(own[:, j]-ref[1][:, j]).max()/max(abs(ref[1][:, j]-(pulse(((P[j]-shift)@ax-tt-S0)/wave))).max(), 1e-9) for j in range(3)]; mov = [100*abs(ref[0][:, j]-ref[1][:, j]).max()/max(abs(ref[1][:, j]-(pulse(((P[j]-shift)@ax-tt-S0)/wave))).max(), 1e-9) for j in range(3)]
    fl = ms.rot(ms.bar(3, 2, 1.6, .8), .3)+[1.1, .7]; fm = impulse/(n1*step)*ax; o = core.solve(dict(room=(ms.rot(ms.PLAIN, .3)+[1.1, .7]), polys=[fl], laws=[[Viscosity(1.)], [Given('force', lambda q: np.outer(fm/ms.area(fl), np.ones(len(q.w))))]], fields=[Field('v', 'flow', ('force',), {('stuff', 1): 'move'})]), 1.); c = o.sp.F['v'].col(('r', 1)); got = o.F[c:c+2, -1]
    print(json.dumps(dict(kind=kind, helper=HELP, wave=wave, Z=Z, per=per, N=s.N, steps=n, echo_err_pct=r3(dif), truth_moves_pct=r3(mov), echo_size=r3([abs(ref[1][:, j]-(pulse(((P[j]-shift)@ax-tt-S0)/wave))).max() for j in range(3)]), impulse=impulse, lost=lost, impulse_vs_lost_pct=100*(impulse/lost-1), start_momentum=mom[0], handed=r3(fm), arrived=r3(got), handed_vs_lost_pct=100*(float(got@ax)*n1*step/lost-1), energy_drift=float(abs(E/E[0]-1).max()), sec=round(time.time()-t0, 1))), flush=True)
