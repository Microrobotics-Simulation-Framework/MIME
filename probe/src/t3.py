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
