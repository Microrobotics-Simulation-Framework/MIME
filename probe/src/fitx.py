"""Can more functions near the body hold what the form's functions miss? By nearest fit only (motion energy), no time passes.
python fitx.py SCENE-DENSITY-b OUT.json o=PREFIX t=.5 kinds=carried,wall,plain2,plain4,plain8
The outside flow at t (o_full#####.npz) is put through the form's functions; then through form + extra functions (turn about, `sweeps` times).
carried: potential = profile(s; L) x fade x quadratic splines of the body's lattice (whole cells) x three directions, L the form's own lengths, s = the wall distance the matter had at t = 0, carried with the outside flow
         (kept every `every` from 0 to t, traced back along it)
wall:    the same with today's wall distance in the place of s (control: same number of functions, nothing carried)
plainN:  wall factor x fade x splines of a lattice N times finer, as many functions as `carried`, kept where the old flow bends most (largest square of its slopes over the support, seen at t - every)"""
import json, resource, sys, time
import numpy as np
from numba import njit
from scipy.interpolate import make_interp_spline
import lean, link, rule, run, scenes, travel, twin3


@njit(cache=False)
def basis(t, x, B):
    """four cubic splines on knots t that live at x, values and slopes; returns the first one's number"""
    n = len(t)-4; k = min(max(np.searchsorted(t, x, side='right')-1, 3), n-1); N = np.zeros((4, 4)); N[0, 0] = 1.
    for p in range(1, 4):
        for j in range(p+1):
            i = k-p+j; v = 0.
            if j > 0 and t[i+p] > t[i]: v += (x-t[i])/(t[i+p]-t[i])*N[p-1, j-1]
            if j < p and t[i+p+1] > t[i+1]: v += (t[i+p+1]-x)/(t[i+p+1]-t[i+1])*N[p-1, j]
            N[p, j] = v
    for j in range(4):
        i = k-3+j; B[j, 0] = N[3, j]; v = 0.
        if j > 0 and t[i+3] > t[i]: v += 3*N[2, j-1]/(t[i+3]-t[i])
        if j < 3 and t[i+4] > t[i+1]: v -= 3*N[2, j]/(t[i+4]-t[i+1])
        B[j, 1] = v
    return k-3


@njit(cache=False)
def spline3(Y, tx, ty, tz, c, out):
    A, B, C = np.zeros((4, 2)), np.zeros((4, 2)), np.zeros((4, 2))
    for q in range(len(Y)):
        i, j, k = basis(tx, Y[q, 0], A), basis(ty, Y[q, 1], B), basis(tz, Y[q, 2], C); v0 = v1 = v2 = v3 = 0.
        for a in range(4):
            for b in range(4):
                s0 = s1 = 0.
                for d in range(4): z = c[i+a, j+b, k+d]; s0 += C[d, 0]*z; s1 += C[d, 1]*z
                v0 += A[a, 0]*B[b, 0]*s0; v1 += A[a, 1]*B[b, 0]*s0; v2 += A[a, 0]*B[b, 1]*s0; v3 += A[a, 0]*B[b, 0]*s1
        out[q, 0] = v0; out[q, 1] = v1; out[q, 2] = v2; out[q, 3] = v3


@njit(cache=False)
def quadr(t, B): B[0, 0], B[1, 0], B[2, 0] = (1-t)**2/2, .5+t-t*t, t*t/2; B[0, 1], B[1, 1], B[2, 1] = t-1, 1-2*t, t


@njit(cache=False)
def weigh(Y, q, cell, half, T):
    U, V, W = np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((3, 2))
    for z in range(len(Y)):
        a, b, c = np.floor(Y[z, 0]/cell), np.floor(Y[z, 1]/cell), np.floor(Y[z, 2]/cell); quadr(Y[z, 0]/cell-a, U); quadr(Y[z, 1]/cell-b, V); quadr(Y[z, 2]/cell-c, W); i0, j0, k0 = int(a)+half[0], int(b)+half[1], int(c)+half[2]
        for i in range(3):
            for j in range(3):
                for k in range(3): T[i0+i, j0+j, k0+k] += q[z]*U[i, 0]*V[j, 0]*W[k, 0]


@njit(cache=False)
def gather(Y, G, w, r, cell, half, col, N, rhs, x, u, mode):
    """mode 0: normal matrix N (upper) and right side from r (n, 3), weights w; 1: flow u of the numbers x. G (n, shapes, 4): value and slopes; number = (spline, direction, shape)"""
    ns = G.shape[1]; U, V, W = np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((3, 2)); I = np.zeros(81*ns, np.int64); C = np.zeros((81*ns, 3))
    for z in range(len(Y)):
        a, b, c = np.floor(Y[z, 0]/cell), np.floor(Y[z, 1]/cell), np.floor(Y[z, 2]/cell); quadr(Y[z, 0]/cell-a, U); quadr(Y[z, 1]/cell-b, V); quadr(Y[z, 2]/cell-c, W); i0, j0, k0 = int(a)+half[0], int(b)+half[1], int(c)+half[2]; m = 0
        if i0 < 0 or j0 < 0 or k0 < 0 or i0+2 >= col.shape[0] or j0+2 >= col.shape[1] or k0+2 >= col.shape[2]: continue
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    s = col[i0+i, j0+j, k0+k]
                    if s < 0: continue
                    f = U[i, 0]*V[j, 0]*W[k, 0]; f0, f1, f2 = U[i, 1]*V[j, 0]*W[k, 0]/cell, U[i, 0]*V[j, 1]*W[k, 0]/cell, U[i, 0]*V[j, 0]*W[k, 1]/cell
                    for l in range(ns):
                        g = G[z, l, 0]; p0, p1, p2 = f0*g+f*G[z, l, 1], f1*g+f*G[z, l, 2], f2*g+f*G[z, l, 3]
                        for d in range(3):
                            I[m] = (s*3+d)*ns+l
                            if d == 0: C[m, 0], C[m, 1], C[m, 2] = 0., p2, -p1
                            elif d == 1: C[m, 0], C[m, 1], C[m, 2] = -p2, 0., p0
                            else: C[m, 0], C[m, 1], C[m, 2] = p1, -p0, 0.
                            m += 1
        if mode == 1:
            for i in range(m):
                for d in range(3): u[z, d] += C[i, d]*x[I[i]]
        else:
            for i in range(m):
                v0, v1, v2 = w[z]*C[i, 0], w[z]*C[i, 1], w[z]*C[i, 2]; rhs[I[i]] += v0*r[z, 0]+v1*r[z, 1]+v2*r[z, 2]
                for j in range(m): N[I[i], I[j]] += v0*C[j, 0]+v1*C[j, 1]+v2*C[j, 2]


def fade(d, sl, D):
    """1 at the wall, 0 with three slopes at D"""
    x = np.clip(1-(d/D)**2, 0, None); return x**3, (-6*d/D**2*x*x)[:, None]*sl


class Extra:
    def __init__(s, kind, body, H, D, L, sf, N, bend, room, Q):
        s.kind, s.body, s.H, s.D, s.sf, s.Q = kind, body, H, D, sf, Q; film = kind.startswith('film'); s.cell = 1/int(kind[5:]) if kind.startswith('plain') else 1/int(kind[4:]) if film else 1.; s.L = [1e9] if kind.startswith('plain') else list(L); s.ns = len(s.L)
        s.half = np.ceil((np.ones(3)*H+D)/s.cell).astype(int)+3; T = np.zeros(2*s.half+4); g = [np.arange(-h_-D, h_+D, .05*max(s.cell, .5))+.013 for h_ in np.ones(3)*H]; Y = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3); d = s.dist(Y)[0]; Y = Y[(d > 0) & (d < D)]; X = Y@Q.T+body.c; Y = Y[np.all((X > room.lo) & (X < room.hi), 1)]
        vol = (.05*max(s.cell, .5))**3; one = np.zeros_like(T); weigh(Y, np.full(len(Y), vol), s.cell, s.half, one); ok = one > .02*s.cell**3
        if s.ns == 1 or film: weigh(Y, vol*bend(Y@Q.T+body.c), s.cell, s.half, T); T[~ok] = -1; k = min(int(ok.sum()), N//(3*s.ns)); lim = np.sort(T.ravel())[-k]; ok &= T >= lim
        s.col = np.full(T.shape, -1); s.col[ok] = np.arange(ok.sum()); s.n = int(ok.sum())*3*s.ns; s.x = np.zeros(s.n)
    def dist(s, Y):
        if np.ndim(s.H) == 0: r = np.sqrt((Y**2).sum(1)); return r-s.H, Y/np.maximum(r, 1e-300)[:, None]
        P = np.zeros((len(Y), 20)); import distq
        if not hasattr(s, 'e'): s.e = distq.edges(s.body.mesh[1])
        e = np.maximum(np.abs(Y)-s.H, 0); r = np.sqrt((e**2).sum(1)); near = r < s.D*3**.5; P[:, 0] = 2*s.D; P[near] = distq.low(Y[near], *s.body.mesh, *s.e); P[r == 0, 0] = 0.; return P[:, 0], P[:, 1:4]
    def shapes(s, Y):
        d, sl = s.dist(Y); f, f1 = fade(d, sl, s.D); G = np.zeros((len(Y), s.ns, 4))
        if s.ns == 1: v, v1 = d*d/(d*d+.0625), (2*d*.0625/(d*d+.0625)**2)[:, None]*sl; G[:, 0, 0] = v*f; G[:, 0, 1:] = v1*f[:, None]+v[:, None]*f1; return G          # wall factor: nought with its slope at the wall, near 1 from half a cell on
        a, a1 = (d, sl) if s.kind == 'wall' or s.kind.startswith('film') else s.sf(Y)
        for l, L in enumerate(s.L): g = -np.expm1(-np.maximum(a, 0)/L); v, v1 = a*(a > 0)-L*g, g[:, None]*a1; G[:, l, 0] = v*f; G[:, l, 1:] = v1*f[:, None]+v[:, None]*f1
        return G
    def fit(s, Y, w, r):
        N, b = np.zeros((s.n, s.n)), np.zeros(s.n); Z = np.zeros((1, 3))
        for q in np.array_split(np.arange(len(Y)), len(Y)//100000+1): gather(Y[q], s.shapes(Y[q]), w[q], r[q], s.cell, s.half, s.col, N, b, s.x, Z, 0)
        dg = np.sqrt(np.maximum(np.diag(N), 1e-300)); M = N/dg[:, None]/dg[None]; M[np.diag_indices(s.n)] += 1e-9; import scipy.linalg as sl; return sl.cho_solve(sl.cho_factor(M, overwrite_a=True), b/dg)/dg
    def flow(s, X):
        """room axes, at places outside the body"""
        Y = (X-s.body.c)@s.Q; u = np.zeros_like(X); i = np.nonzero(np.all(np.abs(Y) < np.ones(3)*s.H+s.D, 1))[0]
        for q in np.array_split(i, len(i)//100000+1): v = np.zeros((len(q), 3)); gather(Y[q], s.shapes(Y[q]), np.zeros(0), np.zeros((0, 3)), s.cell, s.half, s.col, np.zeros((0, 0)), np.zeros(0), s.x, v, 1); u[q] = v@s.Q.T
        return u


def main():
    a = dict(o='', t='.5', every='.0125', kinds='carried,wall,plain2,plain4,plain8', sweeps='3', reach='.75', workers='4', h='1'); name, out = sys.argv[1:3]
    for z in sys.argv[3:]: k, v = z.split('='); assert k in a, k; a[k] = v
    tic = time.time(); say = lambda *q: print(*q, round(time.time()-tic), 's mem %.1f' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6), flush=True); s = run.scene(name); isb = s['body']['kind'] == 'ball'; s['soft'], s['stop'], s['skew'] = True, 0., None; h, rho, t, dt = float(a['h']), s['rho'], float(a['t']), float(a['every']); r = s['room']
    mk = lambda t: (lambda f: twin3.RefBall(f, r['cen']) if isb else twin3.Ref(f))('%s_full%05d.npz' % (a['o'], round(1e5*t+1e-6))); room = lean.Room(r['lo'], r['hi']) if r['kind'] == 'box' else lean.RoundRoom(r['cen'], r['rad']); b = run.solid(s, t); H = s['body']['rad'] if isb else np.array(s['body']['half']); D = float(a['reach']); box = lambda b: np.eye(3) if isb else b.R; Q = box(b); hv = np.ones(3)*H
    if isb: room.lo, room.hi = getattr(room, 'lo', np.array(r['cen'])-r['rad']), getattr(room, 'hi', np.array(r['cen'])+r['rad'])
    class Still:                                                                # before the start: rest
        def at(self, X, c, R=None): return np.zeros_like(X)
    mk0, mk = mk, lambda t: Still() if t < 1e-9 else mk0(t)
    # nodes round the body for s, and the points of the fit between them
    ax = [np.unique(np.round(np.r_[-h_-twin3.grown(0, 1., .003, 1.12, .05), -h_+twin3.grown(0, h_, .003, 1.12, .05), h_-twin3.grown(0, h_, .003, 1.12, .05), h_+twin3.grown(0, 1., .003, 1.12, .05)], 10)) for h_ in hv]; C = [(v[1:]+v[:-1])/2 for v in ax]; W = [np.diff(v) for v in ax]
    Y = np.stack(np.meshgrid(*C, indexing='ij'), -1).reshape(-1, 3); w = (W[0][:, None, None]*W[1][None, :, None]*W[2][None, None]).ravel(); inside = (lambda y: (y**2).sum(1) < H*H) if isb else (lambda y: (np.abs(y) < H).all(1)); way = (lambda y: np.sqrt((y**2).sum(1))-H) if isb else (lambda y: np.sqrt((np.maximum(np.abs(y)-H, 0)**2).sum(1)))
    X = Y@Q.T+b.c; ok = ~inside(Y) & (way(Y) < 1.) & np.all((X > room.lo) & (X < room.hi), 1); Y, w, X = Y[ok], w[ok], X[ok]; say('points', len(Y), 'nodes', [len(v) for v in ax]); sf = None
    if 'carried' in a['kinds']:
        n_ = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3); S = np.zeros(len(n_)); near = np.nonzero((way(n_) < D*1.3) & (way(n_) > 1e-9))[0]; Z = n_[near].copy(); R1 = mk(t); k = int(round(t/dt))
        for j in range(k, 0, -1):                                             # back over one kept interval, in axes that ride with the body
            R0 = mk((j-1)*dt); b1, b0 = run.solid(s, j*dt), run.solid(s, (j-1)*dt); path = travel.Told(b0, b1, dt)
            def rel(y, tau):
                bb, V = path.at(tau); q = box(bb); x_ = y@q.T; f = tau/dt; return ((1-f)*R0.at(x_+bb.c, bb.c, q)+f*R1.at(x_+bb.c, bb.c, q)-V[:3]-np.cross(V[3:], x_))@q
            Z = travel.back(Z, rel, dt, 1, 4); R1 = R0
        S[near] = way(Z); far = way(n_) >= D*1.3; S[far] = way(n_[far]); inn = inside(n_) | (way(n_) <= 1e-9); S[inn] = np.minimum(0., -(hv-np.abs(n_[inn])).min(1)) if not isb else way(n_[inn]); c_ = S.reshape([len(v) for v in ax]); kn = []
        for j in range(3): sp_ = make_interp_spline(ax[j], c_, k=3, axis=j); kn.append(sp_.t); c_ = np.moveaxis(sp_.c, 0, j)
        c_ = np.ascontiguousarray(c_); q_ = np.zeros((len(near[::97]), 4)); spline3(n_[near[::97]], *kn, c_, q_); say('s traced back; spline against nodes', abs(q_[:, 0]-S[near[::97]]).max(), 'share of the points within .3 of the wall whose s is under half their distance', float(((S[near] < .5*way(n_[near])) & (way(n_[near]) < .3)).mean()))
        def sf(y): o = np.zeros((len(y), 4)); spline3(y, *kn, c_, o); return o[:, 0], o[:, 1:]
    m = link.March(room, b, h, e=.25, follow='pull', order=4, mu=1., rho=rho, extra=0., fields='ap', ntet=3 if isb else 2, n=3, reach=1.5, gs=2, tensor=2, inward=True, rise=4, ends=True, nang=60, layers=lean.lengths(1., rho/.01875, h, 4., lean.least(b, h)), sub=1, workers=int(a['workers'])); V = run.rate(s, t); rule.March.rest(m, b, V); L = m.arg['layers']; say('form ready', m.info['unknowns'], 'lengths', L); R1, Rb = mk(t), mk(t-dt); true = R1.at(X, b.c, Q); base = link.March.fluid(m, link.Kept(R1, b, box), V)
    def nearest(extra):
        """the outside flow less the extra functions' flow, put through the form's functions; its flow at the points"""
        src = (lambda P: base.holds['speed'](P)-extra.flow(P)) if extra else base.holds['speed']; new, x, _, q = m.stage(b, 1e-7, [(1., travel.Material(base.where, dict(speed=src)), lambda P: P)], travel.Bits.rigid(V), V); return new.look(X, x)
    def places(e):
        q = w*(e**2).sum(1); o = dict(all=q.sum()); d = way(Y)
        if isb: o['shell .3'] = q[d < .3].sum(); return o
        i = d < .3; o['back face'] = q[i & (Y[:, 0] < -H[0])].sum(); o['front face'] = q[i & (Y[:, 0] > H[0])].sum(); o['sides front half'] = q[i & (abs(Y[:, 0]) <= H[0]) & (Y[:, 0] > 0)].sum(); o['sides back half'] = q[i & (abs(Y[:, 0]) <= H[0]) & (Y[:, 0] <= 0)].sum(); o['beyond .3'] = q[~i].sum(); o['within .1'] = q[d < .1].sum(); return o
    K = 1.; f0 = nearest(None); K = np.load('%s.npz' % a['o']); K = float(K['rows'][-1, -1] if 'rows' in K else K['K'][-1]); un = lambda o: {k: round(1e4*.5*rho*v/K, 2) for k, v in o.items()}; res = dict(args=a, scene=name, K=K, none=un(places(true-f0))); say('FIT none', res['none'])
    def bend(P): o = 0.; return sum((((Rb.at(P+q, b.c, Q)-Rb.at(P-q, b.c, Q))/.02)**2).sum(1) for q in .01*np.eye(3))
    N = None
    for kind in a['kinds'].split(','):
        E = Extra(kind, b, H, D, L, sf, N or 3000, bend, room, Q); N = N or E.n; u = f0; rows = []
        for j in range(int(a['sweeps'])): 
            E.x = E.fit(Y, w, (true-u)@Q); v = E.flow(X); rows.append(un(places(true-u-v))); say('FIT %s sweep %d functions %d' % (kind, j+1, E.n), rows[-1])
            if j+1 < int(a['sweeps']): u = nearest(E)
        res[kind] = dict(n=E.n, rows=rows); json.dump(res, open(out, 'w'), default=float)


if __name__ == '__main__':
    main()
