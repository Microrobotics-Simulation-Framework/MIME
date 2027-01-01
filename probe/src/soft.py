"""soft.py: the step for matter that stores energy (the page's second part of the core, repeats for the bent grid, the coat's placing). One bending body of straight sides; its drive told or given.
python soft.py SCENES.json NAME STEP OUT.json [level=1 passes=2 steps=0 G=..]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D]
import form as fo, grid as gr, kern as kn, step as st
S6 = np.array([[1., 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]])     # corners and side middles of a small triangle, in its shares
def ramp(t): z = min(max(t/.25, 0.), 1.); return z*z*(3-2*z)
class Matter:
    """places X of the matter: corners and side middles of the inside's small triangles; stored energy G/2 [(F00 - F11)^2 + (F01 + F10)^2] a unit of area at rest: quadratic in X."""
    def __init__(s, F, b, G, stretch):
        g = F.G[b]; s.F, s.b, s.g = F, b, g; s.tri = np.arange(F.nc[b], 3*len(g.T)); V = g.small()[s.tri]; P = np.einsum('ki,tix->tkx', S6, V); u, i, inv = np.unique(np.round(P.reshape(-1, 2), 9), axis=0, return_index=True, return_inverse=True); s.rest = P.reshape(-1, 2)[i]; s.T = inv.reshape(-1, 6); s.pick = i; s.N = len(u)
        s.corner = np.array([np.hypot(*(s.rest-x).T).argmin() for x in g.X[np.unique(g.T[g.tag == 1])]]); s.cid = np.unique(g.T[g.tag == 1]); d1 = V[:, 1]-V[:, 0]; d2 = V[:, 2]-V[:, 0]; A = (d1[:, 0]*d2[:, 1]-d1[:, 1]*d2[:, 0])/2; s.area = A.sum(); lam = np.linalg.inv(np.concatenate([V, np.ones((len(V), 3, 1))], 2)).transpose(0, 2, 1)[:, :, :2]
        lam = np.linalg.inv(np.concatenate([V.transpose(0, 2, 1), np.ones((len(V), 1, 3))], 1))[:, :, :2]; s.Dn = []; E = sp.csr_matrix((2*s.N, 2*s.N))
        for L in ((2/3, 1/6, 1/6), (1/6, 2/3, 1/6), (1/6, 1/6, 2/3)):                                   # slopes of the six quadratics at three points (exact)
            L = np.array(L); q = np.zeros((6, 3))
            for k in range(3): q[k, k] = 4*L[k]-1; a, c = k, (k+1) % 3; q[3+k, a] = 4*L[c]; q[3+k, c] = 4*L[a]
            dN = np.einsum('ki,tix->tkx', q, lam); s.Dn.append(dN); n = len(A); r = np.repeat(np.arange(n), 6); j = s.T.ravel(); mk = lambda x, y: sp.csr_matrix((np.concatenate([x.ravel(), y.ravel()]), (np.concatenate([r, r]), np.concatenate([2*j, 2*j+1]))), shape=(n, 2*s.N)); B1 = mk(dN[:, :, 0], -dN[:, :, 1]); B2 = mk(dN[:, :, 1], dN[:, :, 0]); W = sp.diags(A/3*G); E = E+B1.T@W@B1+B2.T@W@B2
        s.C0 = E.tocsr(); c = np.zeros(2); s.X = s.rest@np.array(stretch).T
    def det(s, X): o = [np.linalg.det(np.einsum('tkx,tky->txy', X[s.T], d)) for d in s.Dn]; return float(np.min(o)), float(np.max(o))
    def energy(s, X): x = X.ravel(); return .5*x@(s.C0@x)
    def speeds(s, V, C, col, n):
        """V-matrix: amounts -> speeds of the matter's places, by the table on the straight triangles V"""
        A = np.concatenate([V.transpose(0, 2, 1), np.ones((len(V), 1, 3))], 1); lam = np.linalg.inv(A)[:, :, :2]; P = np.array([gr.POW == k for k in range(4)]); D1 = np.zeros((6, 10, 3))
        for i in range(3): e = gr.POW.copy(); c = e[:, i].copy(); e[:, i] = np.maximum(e[:, i]-1, 0); D1[:, :, i] = kn.MULT*c*np.prod(S6[:, None]**e, 2)
        g = np.einsum('kri,tix,trj->tkjx', D1, lam, C, optimize=True).reshape(-1, 12, 2)[s.pick]; c = np.repeat(col[:, None], 6, 1).reshape(-1, 12)[s.pick]; i = np.repeat(np.arange(s.N), 12); c = c.ravel(); return sp.csr_matrix((np.concatenate([g[:, :, 1].ravel(), -g[:, :, 0].ravel()]), (np.concatenate([2*i, 2*i+1]), np.concatenate([c, c]))), shape=(2*s.N, n))
def place_coat(g, X0, skin):
    """R20: coat corners at the least of area x |F|^2 (1 + 1/det^2) / 2, F from the laid coat; the skin and the inside given in X0. Newton with halvings."""
    T = g.T[g.tag == 0]; X = X0.copy(); free = np.setdiff1d(np.unique(T), skin); Y = g.X[T]; d = np.stack([Y[:, 1]-Y[:, 0], Y[:, 2]-Y[:, 0]], 2); A = np.linalg.det(d)/2; I = np.linalg.inv(d); B = np.stack([-I[:, 0]-I[:, 1], I[:, 0], I[:, 1]], 1); dof = np.full(2*len(X), -1); dof[2*free] = 2*np.arange(len(free)); dof[2*free+1] = dof[2*free]+1; J = np.stack([2*T, 2*T+1], 2).reshape(-1, 6); L = np.zeros((len(T), 4, 6))
    for k in range(3):
        for a in range(2):
            for x in range(2): L[:, 2*a+x, 2*k+a] = B[:, k, x]                                         # F_ax = sum X_ka B_kx
    def val(X, more):
        F = np.einsum('tij,tj->ti', L, X.reshape(-1)[J]); dt = F[:, 0]*F[:, 3]-F[:, 1]*F[:, 2]; n = (F*F).sum(1)
        if (dt <= 0).any(): return np.inf, None, None
        e = (A*n*(1+1/dt**2)/2).sum()
        if not more: return e, None, None
        c = np.stack([F[:, 3], -F[:, 2], -F[:, 1], F[:, 0]], 1); gF = F*(1+1/dt**2)[:, None]-(n/dt**3)[:, None]*c; P = np.zeros((4, 4)); P[0, 3] = P[3, 0] = 1; P[1, 2] = P[2, 1] = -1
        H = np.eye(4)*(1+1/dt**2)[:, None, None]-(2/dt**3)[:, None, None]*(F[:, :, None]*c[:, None]+c[:, :, None]*F[:, None])+(3*n/dt**4)[:, None, None]*c[:, :, None]*c[:, None]-(n/dt**3)[:, None, None]*P; w, Q = np.linalg.eigh(H); H = (Q*np.maximum(w, 1e-6)[:, None])@Q.transpose(0, 2, 1)
        return e, np.einsum('t,tij,ti->tj', A, L, gF), np.einsum('t,tia,tij,tjb->tab', A, L, H, L, optimize=True)
    for it in range(40):
        e, g1, H = val(X, True)
        if not np.isfinite(e): raise st.Stop('coat folded')
        j = dof[J]; k = j >= 0; b = np.bincount(j[k], g1[k], 2*len(free)); r = np.repeat(j[:, :, None], 6, 2); c = r.transpose(0, 2, 1); m = (r >= 0) & (c >= 0)
        du = -np.ravel(st.factor(sp.csr_matrix((H[m], (r[m], c[m])), shape=(len(b), len(b))), True)(b)); s = 1.
        while s > 1e-10:
            Z = X.copy(); Z[free] += s*du.reshape(-1, 2)
            if val(Z, False)[0] <= e*(1+1e-14): X = Z; break
            s /= 2
        if abs(du).max() < 1e-11: return X
    raise st.Stop('coat not settled')

class Soft:
    def __init__(s, F, mid, G, stretch, told, given, body_push=None, turned=0., passes=2, log=print, points=None):
        s.points = points; s.F, s.passes, s.log, s.told, s.given, s.push = F, passes, log, told, given, body_push; s.m = Matter(F, 1, G, stretch); c, z = np.cos(turned), np.sin(turned); R = np.array([[c, -z], [z, c]]); s.m.X = s.m.X@R.T+mid; g = F.G[1]; s.skin = np.unique(g.T[g.tag == 1]); s.P = s.coat(s.m.X); s.dP = np.zeros_like(s.P); s.x = np.zeros(F.n); s.xo = None; s.t = 0.; s.M0 = s.mats(s.P, None, 1)[1]; s.hist = []; s.mass = F.rh[1]*s.m.area; s.J0 = None
    def nodes(s, X): P = np.zeros((len(s.F.G[1].X), 2)); P[s.m.cid] = X[s.m.corner]; return P
    def coat(s, X):
        """all corners when the matter lies at X: the inside's from X, the coat's by R20, started from the laid coat moved by the skin's best rigid fit"""
        g = s.F.G[1]; N = s.nodes(X); a, b = g.X[s.skin], N[s.skin]; ma, mb = a.mean(0), b.mean(0); u, _, w = np.linalg.svd((a-ma).T@(b-mb)); R = (u@np.diag([1, np.sign(np.linalg.det(u@w))])@w).T; Y = (g.X-ma)@R.T+mb
        Y += s.spread(b-(g.X[s.skin]-ma)@R.T-mb); 
        try: return place_coat(g, Y, s.skin)
        except st.Stop:                                                      # the start folds: from the last coat, the skin moved in parts; the same least
            fr = np.setdiff1d(np.unique(g.T[g.tag == 0]), s.skin); Z = s.P.copy() if getattr(s, 'P', None) is not None else g.X.copy(); Z0 = Z.copy(); l, h = 0., .5
            while l < 1:
                h = min(h, 1-l); W = Z0+(l+h)*(Y-Z0); W[fr] = (Z+s.spread(h*(Y-Z0)[s.skin]))[fr]
                try: Z = place_coat(g, W, s.skin); l += h; h *= 1.5
                except st.Stop:
                    h /= 2
                    if h < 1e-3: raise
            return Z
    def spread(s, d):                                                                                 # the skin's own part of the motion, spread smoothly over the laid coat (only a start for the least)
        g = s.F.G[1]; T = g.T[g.tag == 0]; n = len(g.X)
        if not hasattr(s, 'lap'):
            V = g.X[T]; I = np.linalg.inv(np.concatenate([V.transpose(0, 2, 1), np.ones((len(T), 1, 3))], 1))[:, :, :2]; e = np.stack([V[:, 1]-V[:, 0], V[:, 2]-V[:, 0]], 2); K = np.einsum('t,tix,tjx->tij', np.linalg.det(e)/2, I, I); r = np.repeat(T[:, :, None], 3, 2); K = sp.csr_matrix((K.ravel(), (r.ravel(), r.transpose(0, 2, 1).ravel())), shape=(n, n)); s.free = np.setdiff1d(np.unique(T), s.skin); s.lap = (st.factor(K[s.free][:, s.free], True), K[s.free][:, s.skin])
        o = np.zeros((n, 2)); o[s.skin] = d; o[s.free] = -s.lap[0](s.lap[1]@d).reshape(-1, 2); return o
    def mats(s, P, dP, want):
        F = s.F; c = F.place(np.array([[*P[s.skin].mean(0), 0]]), None, {1: (P, np.zeros_like(P) if dP is None else dP)}); pc = F.pieces(c); e = pc[1].sum()-F.area
        if abs(e) > 1e-9*F.area: raise st.Stop('area of the weights off by %.1e' % e)
        M, K, _ = F.sums(c, pc, want); Mw, Kw = F.weakm(c); return (c, pc), M+F.eps*Mw, M, None if K is None else K+F.eps*Kw, K
    def moments(s, M, P):                                                                             # rows: momentum x, y and spin about the middle, over the mass: from the matter's own mass
        c = s.cin; return c
    def step(s, dt, P1, X1):
        F = s.F; m = s.m; geo = []
        for z in st.q2: g, Mt, *_ = s.mats(s.P+z*(P1-s.P), (P1-s.P)/dt, 1); geo.append((g, Mt))
        g1, M1, M1o, K1, K1o = s.mats(P1, None, 3); x0 = s.x; xo = x0 if s.xo is None else s.xo; a, b = x0, 2*x0-xo; none = np.zeros(0, int)
        for k in range(s.passes):
            S2 = []
            for (g, _), z in zip(geo, st.q2): N = F.sums(*g, 4, a+z*(b-a))[2]; S2.append((N-N.T)/2)
            a, b = carry(F, [x[1] for x in geo], S2, s.M0, M1, dt, x0)
        c, pc = g1; i = slice(F.off[1]+F.nc[1], F.off[2]); V = m.speeds(c['V'][i], c['C'][i], F.Col[i], F.n); C = (V.T@m.C0@V).tocsr(); L, mid = s.rows(c, X1); t1, t2 = .75*dt, .25*dt; X0 = m.X.ravel(); T = s.t; r = lambda t: np.array([0. if q is None else q[0]*ramp(t) for q in s.told]); told = [k for k in range(3) if s.told[k] is not None]; gv = np.array([0. if q is None else q*ramp(1)*1. for q in s.given]); gm = np.array([0. if q is None else q for q in s.given])
        load = lambda t: L.T@(gm*ramp(t))+(V.T@s.push(t, m, X1) if s.push else 0.)
        def solve(A, rhs, v):                                                                          # told means by the pushes they take
            f = st.factor(A, True); y = np.ravel(f(rhs)); q = np.zeros(3)
            if told: Lt = L[told].toarray(); Y = f(Lt.T).reshape(F.n, -1); q[told] = np.linalg.solve(Lt@Y, v[told]-Lt@y); y = y+Y@q[told]
            f.free(); return y, q
        y, f1 = solve((2/t1*M1+K1+t1/2*C).tocsr(), 2/t1*(M1@b)+load(T+t1/2)-V.T@(m.C0@X0), (r(T)+r(T+t1))/2); X = X0+t1*(V@y); v = 2*y-b
        x, f2 = solve((M1/t2+K1+t2*C).tocsr(), M1@v/t2+load(T+dt)-V.T@(m.C0@X), r(T+dt)); Xn = (X+t2*(V@x)).reshape(-1, 2); e = lambda M, z: .5*z@(M@z)
        dE = e(M1, x)-e(M1, b)+m.energy(Xn)-m.energy(m.X); los = t1*(y@(K1@y))+t2*(x@(K1@x)); fall = e(M1, x-v)+.5*(Xn.ravel()-X)@(m.C0@(Xn.ravel()-X)); wk = t1*(y@(L.T@f1+load(T+t1/2)))+t2*(x@(L.T@f2+load(T+dt))); return dict(x=x, X=Xn, M1=M1, force=f2, push=(t1*f1+t2*f2)/dt, book2=dE+los+fall-wk, book1=e(M1, b)-e(s.M0, x0)+e(s.M0, a-x0), lost=fall+e(s.M0, a-x0), loss=los, work=wk, energy=e(M1o, x), stored=m.energy(Xn), mean=L@x, mid=mid, g1=g1, det=m.det(Xn), Ko=K1o)
    def rows(s, c, X):
        """mean speeds of the matter (momentum over mass; spin: moment of momentum over sum of r^2) as rows over the amounts"""
        F = s.F; i = slice(F.off[1]+F.nc[1], F.off[2]); V = c['V'][i]; C = c['C'][i]; T, _ = fo.RULE[10]; A = ((V[:, 1, 0]-V[:, 0, 0])*(V[:, 2, 1]-V[:, 0, 1])-(V[:, 1, 1]-V[:, 0, 1])*(V[:, 2, 0]-V[:, 0, 0]))/2; l = np.stack([1-T[:, 0]-T[:, 1], T[:, 0], T[:, 1]], 1); Y = np.einsum('qi,tix->tqx', l, V); w = A[:, None]*T[:, 2]; ar = w.sum(); mid = np.einsum('tq,tqx->x', w, Y)/ar; Y = Y-mid; J = (w*(Y**2).sum(2)).sum()
        lam = np.linalg.inv(np.concatenate([V.transpose(0, 2, 1), np.ones((len(V), 1, 3))], 1))[:, :, :2]; D1 = np.zeros((len(T), 10, 3))
        for k in range(3): e = gr.POW.copy(); q = e[:, k].copy(); e[:, k] = np.maximum(e[:, k]-1, 0); D1[:, :, k] = kn.MULT*q*np.prod(l[:, None]**e, 2)
        g = np.einsum('qrk,tkx,trj->tqjx', D1, lam, C, optimize=True); u = np.stack([g[..., 1], -g[..., 0]], -1); R = np.zeros((3, F.n)); k = F.Col[i]
        for q, v in enumerate((np.einsum('tq,tqj->tj', w, u[..., 0])/ar, np.einsum('tq,tqj->tj', w, u[..., 1])/ar, np.einsum('tq,tqj->tj', w, Y[:, :, None, 0]*u[..., 1]-Y[:, :, None, 1]*u[..., 0])/J)): np.add.at(R[q], k, v)
        return sp.csr_matrix(R), mid
    def advance(s, dt, most=40):
        w = time.time(); tol = 1e-8*.03*s.F.H/.25; X1 = s.m.X+dt*s.lastv if s.hist else s.m.X; xs, rs = [], []
        for k in range(1, most+1):                                                                     # repeats, the next guess from the last few (changes the path, not the answer)
            P1 = s.coat(X1); o = s.step(dt, P1, X1); r = o['X']-X1; xs.append(X1.ravel()); rs.append(r.ravel())
            if abs(r).max() < tol: break
            xs, rs = xs[-6:], rs[-6:]; X1 = o['X']
            if len(rs) > 1: dR = np.stack([rs[-1]-z for z in rs[:-1]], 1); dX = np.stack([xs[-1]-z for z in xs[:-1]], 1); q = np.linalg.lstsq(dR, rs[-1], rcond=1e-10)[0]; X1 = (xs[-1]+rs[-1]-(dX+dR)@q).reshape(-1, 2)
        else: raise st.NotSettled('bent grid moves %.1e after %d repeats' % (abs(r).max(), most))
        if o['det'][0] <= 0: raise st.Stop('matter folded: det F %.3f' % o['det'][0])
        c, pc = o['g1']; al, wa = s.F.sums(c, s.F.pieces(c, s.F.theta/2, 14), 8, o['x'], True); al = al[1]/max(o['x']@(o['Ko']@o['x']), 1e-300)-1; o['water_energy'], o['water_loss'] = wa[0]/2, wa[1]*dt; o['flow'] = [] if s.points is None else s.F.flow(c, o['x'], s.points); abs(al) > 1e-3 and s.log('ALARM: friction summed again differs by %.2e' % al)
        s.lastv = (o['X']-s.m.X)/dt; s.dP = (P1-s.P)/dt; s.xo = s.x; s.x = o['x']; s.P = P1; s.m.X = o['X']; s.M0 = o['M1']; s.t += dt; h = {k2: v for k2, v in o.items() if k2 not in ('x', 'X', 'M1', 'g1', 'Ko')}; h.update(t=s.t, repeats=k, alarm=al, wall=time.time()-w, corners=s.P[s.F.kn[1]].tolist()); s.hist.append(h); return h
def carry(F, Ms, S2, M0, M1, dt, x0): a, b, _ = st.March.carry(type('o', (), dict(F=F))(), Ms, S2, M0, M1, dt, x0[:, None], np.zeros(0, int), np.zeros((0, 1))); return a[:, 0], b[:, 0]
def main(a):
    f, name, dt, out = a[:4]; o = dict(z.split('=') for z in a[4:]); J = json.load(open(f)); d = J['scenes'][name]; dt = float(dt); lev = float(o.get('level', 1)); r = d['rest']; G = float(o.get('G', d['G'])); dr = d.get('drive', {}); word = [dr.get(k, 'free') for k in ('x', 'y', 'turn')]; num = lambda w: 1. if w.split()[1] == 'r(t)' else float(w.split()[1].replace('*r(t)', ''))
    told = [(num(w),) if w.startswith('told') else None for w in word]; given = [num(w) if w.startswith('given') else None for w in word]; push = None; log = []; say = lambda z: (print(z, flush=True), log.append(z))
    if 'push_per_area' in d:                                                                          # carried by the matter, in room axes, a function of its place at rest
        amp = 250. if '250*' in d['push_per_area'] and '2500*' not in d['push_per_area'] else 2500.
        def push(t, m, X):
            g = np.sin(np.pi*t/.6)**2 if t < .6 else 0.; N = (.0, 0, 0, 1/3, 1/3, 1/3); f = np.zeros((m.N, 2)); V = m.rest[m.T]; A = abs((V[:, 1, 0]-V[:, 0, 0])*(V[:, 2, 1]-V[:, 0, 1])-(V[:, 1, 1]-V[:, 0, 1])*(V[:, 2, 0]-V[:, 0, 0]))/2
            for k in (3, 4, 5): Y = m.rest[m.T[:, k]]; np.add.at(f, m.T[:, k], (A/3)[:, None]*amp*g*(np.array([1, .3])+Y@np.array([[0, .5], [.5, 0]])))
            return f.ravel()
    import run as rn; fkw = {k: rn.KEYS[k](o[k]) for k in rn.KEYS if k in o}; ('law' in fkw or 'wall' in fkw) and fkw.setdefault('lay', dt)
    F = fo.Form(J['common']['room'], [dict(box=[r['w'], r['h']], G=G, rho=float(d['density']))], d['density'], level=lev, **fkw); s = Soft(F, np.array(d['middle'], float), G, d.get('stretch_at_start', np.eye(2)), told, given, push, d.get('turned', 0.), int(o.get("passes", 2)), say, json.load(open(o['points'])) if 'points' in o else d.get('points')); say('%s step %g: %d amounts' % (name, dt, F.n)); end = 'done'
    dump = lambda: json.dump(dict(scene=name, step=dt, options=o, eps=F.eps, amounts=F.n, end=end, log=log, hist=[{k: np.asarray(v).tolist() for k, v in h.items()} for h in s.hist]), open(out, 'w'))
    try:
        for i in range(int(o.get('steps', 0)) or int(round(d['T']/dt))):
            try: h = s.advance(dt)
            except st.NotSettled as e: say('HALVED at t %.4f: %s' % (s.t, e)); s.advance(dt/2); h = s.advance(dt/2)
            say('t %.4f force %s push %s mean %s mid %s E %.5g stored %.5g books %.1e %.1e det %.3f %.3f alarm %.1e repeats %d %.0f s' % (h['t'], np.array2string(h['force'], precision=5), np.array2string(h['push'], precision=5), np.array2string(h['mean'], precision=4), h['mid'].round(5), h['energy'], h['stored'], h['book1'], h['book2'], *h['det'], h['alarm'], h['repeats'], h['wall'])); dump()
    except st.Stop as e: end = 'STOP at t %.4f: %s' % (s.t, e); say(end)
    dump()
if __name__ == '__main__': main(sys.argv[1:])
