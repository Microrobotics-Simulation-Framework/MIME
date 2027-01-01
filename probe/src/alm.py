"""alm.py: a march with alarms. python alm.py FILE.json:NAME --point P --dt .05 --what sum,gauge,pass,two,half,lie,cells,rich --fault NAME --out out.json
Every shadow step starts from the same old flow and is thrown away. Signed differences are written; lines and verdicts are read later."""
import sys, json, time, argparse, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from numba import njit
import march, form as fm, step as st, table as tb, free as fr, soft as so, cut as ct
COUNT = dict(points_geo=0, points_K=0, points_N=0, points_read=0, solves=[])
def counted():
    F, D = fm.Form, st.Direct; m, l, p, i, c = F.mats, F.loss, F.pieces, D.__init__, D.raw
    def mats(s, q, V=None, c=None, only=None): COUNT['points_K' if c is None else 'points_N'] += len(q['X']); return m(s, q, V, c, only)
    def loss(s, q, x): COUNT['points_read'] += len(q['X']); return l(s, q, x)
    def pieces(s, v): o = p(s, v); COUNT['points_geo'] += len(o['X']); return o
    def init(s, A, spd): COUNT['solves'].append(('chol' if spd else 'lu', A.shape[0])); return i(s, A, spd)
    F.mats, F.loss, F.pieces, D.__init__ = mats, loss, pieces, init
def tally(): o = dict(COUNT, lu=sum(k == 'lu' for k, n in COUNT['solves']), chol=sum(k == 'chol' for k, n in COUNT['solves']), rows=sum(n for k, n in COUNT['solves'])); o.pop('solves'); COUNT.update(points_geo=0, points_K=0, points_N=0, points_read=0, solves=[]); return o
# ---- state of a march: taken, put back
KEYS = ('x', 'old', 'p', 'rl', 'end', 'X', 'k', 'V', 'dv', 'next', 'new', 'a', 'first', 'mid')
def take(S): return {k: getattr(S, k) for k in KEYS if hasattr(S, k)}
def put(S, o): [setattr(S, k, v) for k, v in o.items()]; [delattr(S, k) for k in KEYS if hasattr(S, k) and k not in o]
# ---- the old flow read on another grid
@njit(cache=True)
def _find(P, T, lo, h, nx, ny, ptr, lst):
    o = np.full(len(P), -1, np.int64)
    for p in range(len(P)):
        i, j = int((P[p, 0]-lo[0])/h), int((P[p, 1]-lo[1])/h)
        if i < 0 or j < 0 or i >= nx or j >= ny: continue
        best = -1e-7; c = i*ny+j
        for q in range(ptr[c], ptr[c+1]):
            t = lst[q]; a, b, d = T[t, 0], T[t, 1], T[t, 2]; A = (b[0]-a[0])*(d[1]-a[1])-(b[1]-a[1])*(d[0]-a[0]); u, v = P[p, 0]-a[0], P[p, 1]-a[1]; l1 = (u*(d[1]-a[1])-v*(d[0]-a[0]))/A; l2 = ((b[0]-a[0])*v-(b[1]-a[1])*u)/A; m = min(l1, l2, 1-l1-l2)
            if m > best: best = m; o[p] = t
    return o
def find(P, T, h=.05):
    lo = T.min((0, 1))-1e-9; hi = T.max((0, 1)); nx, ny = (np.ceil((hi-lo)/h).astype(int)+1); a = ((T.min(1)-lo)/h).astype(int); b = ((T.max(1)-lo)/h).astype(int); L = []
    for t in range(len(T)):
        i, j = np.meshgrid(np.arange(a[t, 0], b[t, 0]+1), np.arange(a[t, 1], b[t, 1]+1), indexing='ij'); L.append(np.stack([(i*ny+j).ravel(), np.full(i.size, t)], 1))
    L = np.concatenate(L); L = L[np.argsort(L[:, 0], kind='stable')]; ptr = np.searchsorted(L[:, 0], np.arange(nx*ny+1)); return _find(P, T, lo, h, nx, ny, ptr, L[:, 1])
def slopes(F, v, xs, P):
    """psi_x, psi_y of the amounts xs at points P outside the bodies"""
    g = F.geo(v); cs = g['cs']; n = len(P); tags = np.full((n, F.nb), -1)
    for i, b in enumerate(F.b):
        T = b.G.small(); T = T if i == 0 else np.stack([cs[i, 0]*T[..., 0]-cs[i, 1]*T[..., 1]+cs[i, 2], cs[i, 1]*T[..., 0]+cs[i, 0]*T[..., 1]+cs[i, 3]], -1); k = np.flatnonzero(b.live); q = find(P, T[k]); tags[:, i] = np.where(q >= 0, k[np.maximum(q, 0)]+F.first[i], -1)
        if b.skin.curved and i:                     # between the polygon of the first corners and the true circle: the nearest inner triangle, carried on
            r = P-cs[i, 2:]; d = np.hypot(*r.T); m = np.flatnonzero((q < 0)&(d < b.skin.R*1.02))
            if len(m): c = T[k].mean(1); tags[m, i] = [k[int(((c-p)**2).sum(1).argmin())]+F.first[i] for p in P[m]]
    act = (tags >= 0)&~F.nil[np.maximum(tags, 0)]; code = (act*2**np.arange(F.nb)).sum(1); o = np.zeros((len(xs), n, 2))
    for c in np.unique(code):
        K = np.flatnonzero(code == c)
        for a in range(0, len(K), 12000): k = K[a:a+12000]; own = np.arange(len(k)); WT, WS = F.weights(P[k], own, tags[k], act[k[0]], g, 3, 0); [o.__setitem__((j, k), fm._field(P[k], own, tags[k], g['C'], g['L'], F.tab, F.dof, F.zd, cs, WT, WS, 3, np.asarray(x, float))[1:].T) for j, x in enumerate(xs)]
    return o
@njit(cache=True)
def _load(X, wt, own, tags, C, L, tab, dof, zd, cs, WT, WS, rho, g, o):
    mx = 12*len(tab)+4*len(zd); ids = np.empty(mx, np.int64); out = np.empty((mx, 6)); mono = np.empty((10, 6))
    for p in range(len(X)):
        k = fm._shape(X[p, 0], X[p, 1], tags[own[p]], C, L, tab, dof, zd, cs, WT, WS, p, 3, ids, out, mono)
        for f in range(k):
            for j in range(g.shape[0]): o[ids[f], j] += wt[p]*rho*(out[f, 1]*g[j, p, 0]+out[f, 2]*g[j, p, 1])
MW = [1.]
def move(SA, SB, vB):
    """SB gets SA's old flows: the nearest in moving energy among what its own grid can hold, speeds of the bodies kept"""
    F = SB.F; q = F.pieces(vB); SB.end = SB.places(vB); xs = [SA.x, SA.old]; G = slopes(SA.F, SA.end['v'], xs, q['X']); o = np.zeros((F.n, 2)); g = q['g']
    for a, b, grp in F._chunks(q): WT, WS = F.weights(q['X'][a:b], q['own'][a:b], q['tags'], q['act'][q['own'][a]], g, 3, 0); _load(q['X'][a:b], q['w'][a:b], q['own'][a:b], q['tags'], g['C'], g['L'], F.tab, F.dof, F.zd, g['cs'], WT, WS, F.rho, G[:, a:b], o)
    COUNT['points_read'] += 3*len(q['X']); t = F.zd[1:, 1:].ravel(); ta = SA.F.zd[1:, 1:].ravel(); f = np.setdiff1d(np.arange(F.n), t); M = SB.end['Mo']+MW[0]*(SB.end['M']-SB.end['Mo']); X = np.zeros((F.n, 2)); X[t] = np.stack([x[ta] for x in xs], 1); D = st.Direct(M[f][:, f].tocsr(), True); X[f] = D(o[f]-M[f][:, t]@X[t]); D.free(); SB.x, SB.old = X.T.copy(); SB.p = SB.rl = None; SB.k = SA.k; SB.X = {}
    e = lambda M, x: x@(M@x)/2; return e(SB.end['Mo'], SB.x)/max(e(SA.end['Mo'], SA.x), 1e-300)-1
# ---- alarms on the step just tried (told bodies, plain step)
def rich(F, fun):
    th, F.theta = F.theta, min(F.theta, 1.)/2; F.rule((tb.product(8), 8)); o = fun(); F.theta = th; F.rule(*PLANT); return o
PLANT = []
def dual(S, dt):
    """z: the friction solve's answer to unit pushes of the told speeds; W: the same through the carrying solve"""
    D, A, f, Y, Wk, P, G, V1, c0k, _ = S.kept; n = S.n; t = S.t; z = np.zeros((n, len(t))); z[t] = np.eye(len(t)); z[S.zfr] = S.zfree; W = np.zeros((2*n, len(t))); W[t] = W[t+n] = np.eye(len(t)); r = np.r_[np.zeros((n, len(t))), S.new['M']@z]; At = A.T.tocsr(); d = np.setdiff1d(np.arange(2*n), f); W[f] = D.T(r[f]-At[f][:, d]@W[d]); return z, W
def alarm_sum(S, dt, z, W, b, x0):
    """(a): what a richer sum changes in every force number, to first order; and the plain relative change of the loss"""
    F, n = S.F, S.n; D, A, f, Y, Wk, P, G, _, c0k, _ = S.kept; Y = Y[:, 0]; x = S.next[0]
    def go(): p1 = F.pieces(S.new['v']); M1, K1 = F.mats(p1); M0 = F.mats(F.pieces(S.end['v']))[0]; I = [F.mats(F.pieces(v), V, c) for (v, V), (M, N, c) in zip(G, c0k)]; return M1, K1, M0, I
    R = rich(F, go); dM1, dK, dM0 = R[0]-(S.new['Mo']-S.I), R[1]-S.new['Ko'], R[2]-(S.end['Mo']-S.I); aa, ab, ba, bb = dM0/2, 0*dM0, 0*dM0, dM1/2
    for g, (M2, N2), (M, N, c) in zip(st.GT, R[3], c0k): dM, dN = M2-M, N2-N; s = ((dN-dN.T)/2 if S.skew else dN)*dt; aa = aa+(1-g)**2/2*s; ab = ab+dM/4+g*(1-g)/2*s; ba = ba-dM/4+g*(1-g)/2*s; bb = bb+g*g/2*s
    a, bb_ = Y[:n], Y[n:]; core = z.T@(dM1@(x-b)+dt*(dK@x)); car = W[:n].T@(aa@a+ab@bb_-dM0@x0)+W[n:].T@(ba@a+bb@bb_); return dict(core=(core/dt).tolist(), carry=(car/dt).tolist(), loss=float((x@(dK@x))/(x@(S.new['Ko']@x)))), R
def gauge(S, dt, R):
    """(b): the worst priced flow of the whole friction solve, and cell by cell"""
    f = S.zfr; A = (S.new['M']+dt*S.new['K'])[f][:, f].tocsr(); A2 = A+((R[0]-S.new['Mo']+S.I)+dt*(R[1]-S.new['Ko']))[f][:, f].tocsr(); D = st.Direct(A, True); k = [0]
    def inv(b): k[0] += 1; return D(np.asarray(b).ravel())
    try: w = sl.eigsh(A2, k=1, M=A, Minv=sl.LinearOperator(A.shape, inv), which='LA', tol=.02, ncv=12, maxiter=40, return_eigenvectors=False)[0]
    except Exception as e: w = getattr(e, 'eigenvalues', np.array([np.nan])); w = float(w[0]) if len(w) else float('nan')
    D.free(); return float(w), k[0]
def cells(F, v, dt):
    """cell by cell of the room's grid where a body's fade acts: greatest ratio of rich energy to own, M + dt K, of the flows living there"""
    def blocks(p):
        g = p['g']; r, m = F._law(p); O = {}
        for a, b, grp in F._chunks(p):
            act = p['act'][p['own'][a]]
            if not act[1:].any(): continue
            o = p['own'][a:b]; WT, WS = F.weights(p['X'][a:b], o, p['tags'], act, g, 6, 0)
            for i in range(len(grp)-1): s = slice(grp[i], grp[i+1]); I, J, V = fm._mats(p['X'][a:b][s], p['w'][a:b][s], o[s], p['tags'], np.array([0, grp[i+1]-grp[i]]), g['C'], g['L'], F.tab, F.dof, F.zd, g['cs'], WT[:, :, s], WS[:, :, s], 6, r, m, 0); O.setdefault(int(p['tags'][o[grp[i]], 0])//3, []).append((I, J, V.real+dt*V.imag))
        return O
    A = blocks(F.pieces(v)); B = rich(F, lambda: blocks(F.pieces(v))); best = []
    for c in A:
        if c not in B: continue
        ids = np.unique(np.concatenate([q[0] for q in A[c]])); n = len(ids); d = lambda L: sp.coo_matrix((np.concatenate([q[2] for q in L]), (np.searchsorted(ids, np.concatenate([q[0] for q in L])), np.searchsorted(ids, np.concatenate([q[1] for q in L])))), shape=(n, n)).toarray(); a, b = d(A[c]), d(B[c]); s = 1/np.sqrt(np.maximum(np.diag(b), 1e-300)); a, b = a*s[:, None]*s, b*s[:, None]*s; w, U = np.linalg.eigh(a); k = w > 1e-9*w[-1]; Q = U[:, k]/np.sqrt(w[k]); best.append((float(np.linalg.eigvalsh(Q.T@b@Q)[-1]), c))
    return sorted(best)[-3:][::-1]
# ---- marches
class Told:
    def __init__(s, d, rho, H, hard, fault, dens=None, turn=0., cap=1.):
        s.d = d; B = march.build(d, H, rho, hard=hard).b if cap == 1. else [fm.room(*d['room'], H/2, .6, cap*H, 1., .5)]+march.build(d, H, rho, hard=hard).b[1:]
        s.F = fm.Form(B, d['mu'], rho, 2.5e-6*(H/.25)); s.q0 = np.array(d['q0'], float); s.turn = np.array([[0, 0, turn*2*np.pi/len(b.G.skin)] if b.skin.curved else [0, 0, 0] for b in B[1:]], float); s.W = np.array(d['move']['V'], float); s.S = st.Sim(s.F, s.q0+s.turn, [True]*len(s.q0), 1 if fault == 'one' else 2, fault != 'noskew')
    def pose(s, t): return s.q0+s.turn+march.ramp(t)[0]*s.W
    def rate(s, t): return march.ramp(t)[1]*s.W
    def go(s, t0, dt, **k): f, b = s.S.step(dt, s.pose(t0+dt), s.rate(t0+dt), lambda g: (s.pose(t0+g*dt).ravel(), s.rate(t0+g*dt).ravel()), **k); return f.ravel()
    def jump(s, t0, dt, **k): f = s.go(t0, dt, **k); s.S.accept(); return f, f
class Free:
    def __init__(s, d, rho, H, hard, fault, turn=0., cap=1.):
        mv = d['move']; nb = len(d['bodies']); s.d = d; B = march.build(d, H, rho, dens=mv['density_ratio'], hard=hard).b
        if cap != 1.: B[0] = fm.room(*d['room'], H/2, .6, cap*H, 1., .5)
        s.F = fm.Form(B, d['mu'], rho, 2.5e-6*(H/.25)); s.q0 = np.array(d['q0'], float); s.turn = np.array([[0, 0, turn*2*np.pi/len(b.G.skin)] if b.skin.curved else [0, 0, 0] for b in B[1:]], float); s.S = st.Sim(s.F, s.q0+s.turn, [False]*nb, 2); s.nb = nb; s.p = np.array(mv['push_per_density'], float)*rho; Tp = mv['push_time']; s.I = lambda t: (lambda z: Tp*(3*z*z-2*z**3))(min(max(t/Tp, 0.), 1.)); s.halved = []
        def load(f): z = np.zeros(s.S.n); z[s.S.z[:, 1:]] = f; return z
        s.S.load = load
    def jump(s, t0, dt, deep=0, **k):
        told = np.zeros(s.nb, bool); no = lambda t: np.zeros((s.nb, 3))
        try: fr.balance(s.S, s.d, dt, t0, s.p*(s.I(t0+dt)-s.I(t0))/dt, told, no, no, print); s.S.accept()
        except st.Unsettled as e:
            if deep == 4: raise SystemExit('STOP free bodies %s' % e)
            s.halved.append([t0, dt]); s.jump(t0, dt/2, deep+1); s.jump(t0+dt/2, dt/2, deep+1)
        v = s.S.x[s.S.z[:, 1:]].ravel().copy(); q = s.S.end['v']; return v, v
    def place(s): return s.S.end['v']-s.turn.ravel()
class Soft:
    def __init__(s, D, name, H):
        s.d = d = D['scenes'][name]; s.F, v, X, s.told, s.amp, s.m = so.scene(d, d.get('room') or D['common']['room'], d.get('mu', 1.), H); s.S = st.Sim(s.F, v, s.told[None], 2, X=X); s.V0 = np.zeros(3); s.rho = d['density']
    def jump(s, t0, dt, deep=0, **k):
        t1 = t0+dt; on = so.load(s.d, s.m, 1, s.amp, s.told, t0, t1); on.S = s.S; h = tuple((s.amp*so.r(t))[s.told] for t in (t0, t1)); V0 = s.S.end['R'][1].T@s.S.x
        try: fo, b = s.S.settle(dt, np.zeros((1, 3)), lambda g: (np.zeros(3), np.zeros(3)), on, h)
        except st.Unsettled as e:
            if deep: raise SystemExit('STOP %s' % e)
            a, _ = s.jump(t0, dt/2, 1); c, e = s.jump(t0+dt/2, dt/2, 1); return (a+c)/2, e
        s.S.accept(); dr = fo[0]+on.total*~s.told; V = s.S.end['R'][1].T@s.S.x; c, A, J = s.S.mid[1]; P = dr-s.rho*np.array([A, A, J])*(V-V0)/dt; return P, P
def main():
    a = argparse.ArgumentParser(); a.add_argument('scene'); a.add_argument('--point', default='FLAGSHIP'); a.add_argument('--dt', type=float, default=.05); a.add_argument('--H', type=float, default=.25); a.add_argument('--what', default=''); a.add_argument('--fault', default=''); a.add_argument('--win', type=int, default=4); a.add_argument('--every', type=int, default=1); a.add_argument('--n', type=int); a.add_argument('--out', default='out.json'); a.add_argument('--start', type=int, default=0); a.add_argument('--skip', type=int, default=1); a.add_argument('--mw', type=float, default=1e-4); a.add_argument('--turn', type=float, default=0.); z = a.parse_args()
    MW[0] = z.mw; counted(); f, _, n = z.scene.partition(':'); D = json.load(open(f)); what = [w for w in z.what.split(',') if w]; hard = z.point == 'HARD'; fault = z.fault
    if fault.startswith('points'):                  # planted: a poorer rule everywhere (points3 = 3 x 3 on a piece)
        m = int(fault[6:]); PLANT[:] = [(tb.product(m), m)]
    if fault.startswith('coarse'): m = int(fault[6:]); PLANT[:] = [(tb.product(m), max(m, 4))]      # few points AND no finer pieces where a gap is small
    soft = 'scenes' in D
    if soft: mk = lambda H=z.H, **k: Soft(D, n, H); T = D['scenes'][n]['T']; kind = 'soft'
    else:
        d = D[n]; rho = d['rho'][z.point]*(1.01 if fault == 'dense' else 1.); T = d['T']; kind = d['move']['kind']; C = Free if kind == 'free' else Told; mk = lambda H=z.H, **k: C(d, rho, H, hard, fault, **k)
    A = mk(turn=z.turn) if z.turn else mk(); PLANT and A.F.rule(*PLANT); fault.startswith('coarse') and setattr(A.F, 'theta', 1e9); S = A.S; N = z.n or int(round(T/z.dt)); o = dict(scene=n, point=z.point, dt=z.dt, H=z.H, fault=fault, turn=z.turn, kind=kind, n=A.F.n, t=[], F=[], V=[], q=[], rem=[], sec=[], alarms=[], shadows=[], count=[], halved=[]); S.keep = kind == 'line'; B = {}; branch = {}
    other = dict(lie=dict(turn=z.turn+.5, cap=.88), same=dict(turn=z.turn)); dt = z.dt
    def shadow(w, k0, L):                            # a window of L steps from the state at step k0, thrown away: the forces at the ends (half: and the mean) of each
        t0 = k0*dt; keep = take(S); keepA = S.keep; S.keep = False; R = []; tally(); w0 = time.time(); miss = None
        try:
            if w in ('half', 'step', 'wrong'):
                if w == 'half': S.old = (S.x+S.old)/2
                if w == 'wrong': S.x = S.old
                if w != 'half': R = [A.jump(t0+i*dt, dt) for i in range(L)]
                else: X = [A.jump(t0+i*dt/2, dt/2) for i in range(2*L)]; R = [((X[2*i][0]+X[2*i+1][0])/2, X[2*i+1][1]) for i in range(L)]
            elif w == 'rich': R = rich(S.F, lambda: (put(S, dict(take(S), end=S.places(S.end['v']))), [A.jump(t0+i*dt, dt) for i in range(L)])[1])
            elif w == 'three': S.passes += 1; R = [A.jump(t0+i*dt, dt) for i in range(L)]; S.passes -= 1
            else:
                if w not in B: B[w] = mk(H=.7*z.H) if w == 'cells' else mk(**other[w]); PLANT and B[w].F.rule(*PLANT)
                C = B[w]; v = S.end['v'].reshape(-1, 3)-A.turn+C.turn; miss = move(S, C.S, v.ravel()); hasattr(S, 'V') and setattr(C.S, 'V', S.V); R = [C.jump(t0+i*dt, dt) for i in range(L)]
        except (SystemExit, st.Unsettled, ct.Halvings) as e: o['shadows'].append(dict(what=w, k0=k0, stop=str(e)[:150])); print('shadow', w, k0, 'STOP', str(e)[:150], flush=True)
        S.keep = keepA; put(S, keep)
        if R: o['shadows'].append(dict(what=w, k0=k0, mean=[r[0].tolist() for r in R], end=[r[1].tolist() for r in R], miss=miss, count=tally(), sec=time.time()-w0))
    for k in range(N):
        t0 = k*dt
        if k >= z.start and k % (z.win*z.skip) == 0: [shadow(w, k, min(z.win, N-k)) for w in what if w in ('half', 'lie', 'cells', 'same', 'step', 'wrong', 'rich', 'three')]
        tally(); st.REM.clear(); w0 = time.time(); al = dict(k=k); x0 = S.x
        if kind == 'line':
            S.twin = [tw['x'], tw['p']] if 'twin' in what and S.k >= 2 else None; F = A.go(t0, dt); F2 = F; S.twin = None
            if 'twin' in what:                       # the two-step rule marched beside the plain one on the SAME matrices: one more factor, two more right sides, no sums
                B_, r1 = S.tw
                if S.k < 2: tw = dict(x=S.next[0], p=S.next[1], rl=S.next[2]); al['twin'] = F.tolist()
                else: z_, S.keep = S.zfree, False; x2, r2, _ = S.core((S.new['M']+2/3*dt*S.new['K']).tocsr(), S.new['M']@(4*B_[:, 1]-B_[:, 2])/3, A.rate(t0+dt).ravel(), np.zeros(0)); r = 1.5*r2+2*r1[:, 1]-(r1[:, 2]+tw['rl'])/2; tw = dict(x=x2, p=B_[:, 1], rl=r1[:, 1]); al['twin'] = (r[S.t]/dt).tolist(); S.zfree, S.keep = z_, True
            al['count'] = tally(); al['sec'] = time.time()-w0; E = S.new['Mo']; e = lambda y: float(y@(E@y)/2)
            if len(S.ways) > 1: b1, b2 = S.ways[-2:]; al['pass_energy'] = e(b2-b1)/max(e(b1), 1e-300)
            if k >= z.start:
                zz, W = dual(S, dt); b = S.next[1]; tk = S.t
                if len(S.ways) > 1: al['pass_force'] = (-(zz.T@(S.new['M']@(b2-b1)))/dt).tolist()
                rd = k % z.every == 0
                if rd and ('sum' in what or 'gauge' in what): al['sum'], R = alarm_sum(S, dt, zz, W, b, x0)
                if rd and 'gauge' in what: al['gauge'], al['gauge_solves'] = gauge(S, dt, R); al['cells'] = cells(S.F, S.new['v'], dt) if k % (4*z.every) == 0 else None
            S.kept[0].free(); S.kept = None
            if 'two' in what and S.k >= 2: keep = take(S); S.keep = False; al['two'] = A.go(t0, dt, two=True).tolist(); S.keep = True; put(S, keep)
            if 'pass' in what and S.passes == 1: keep = take(S); S.keep = False; S.passes = 2; G = A.go(t0, dt); b1, b2 = S.ways[-2:]; al['pass_energy'] = e(b2-b1)/max(e(b1), 1e-300); al['pass_force'] = (G-F).tolist(); S.passes = 1; S.keep = True; put(S, keep)
            S.accept()
        else: F, F2 = A.jump(t0, dt); al['count'] = tally(); al['sec'] = time.time()-w0
        al['rem'] = max([r for m, r in st.REM]+[0.]); o['t'].append(t0+dt); o['F'].append(np.asarray(F2).tolist()); o['alarms'].append(al); hasattr(A, 'place') and o['q'].append(A.place().tolist()); o['halved'] = getattr(A, 'halved', [])
        print('%.3f' % (t0+dt), np.array2string(np.asarray(F2), precision=4, max_line_width=250), {a: b for a, b in al.items() if a not in ('count',)}, '%.0fs' % (time.time()-w0), flush=True); json.dump(o, open(z.out, 'w'))
if __name__ == '__main__': main()
