"""Time rules on the riding fitted mesh (rm.py, run.py). python rules.py OUT rule=BDF scene=... dt=... [T= sub= fault=noskew g_...]
CARRY: centred size-keeping transport relative to the mesh, no pressure, outside the solve. SOLVE: symmetric positive (mass/step + friction + volume), walls at told speed."""
import scipy.sparse.linalg, sys, json, time, resource, numpy as np, rm, run, scn
from rm import sp, MH, NOD, N5, D5, W5
GA = 1-.5**.5; RR = (1-GA)/GA
class Sol:
    """direct solve that checks itself; falls back to the slower program when the fast one loses the answer"""
    bad = 0
    def __init__(s, A): s.A = A; s.p = rm.Pardi(A); s.l = None
    def __call__(s, b):
        if s.l is None:
            x = s.p(b); r = s.A@x-b
            if np.isfinite(x).all() and abs(r).max() < 1e-11*abs(b).max(): return x
            Sol.bad += 1; s.l = sp.linalg.splu(s.A.tocsc())
        x = s.l.solve(b); return x+s.l.solve(b-s.A@x)
    def free(s): s.p.free(); s.l = None
class R(run.March):
    def __init__(s, S, dt, rule, sub=4, fault='', **k):
        super().__init__(S, dt, **k); s.rule, s.sub, s.fault = rule, sub, fault; s.good = []; s.pl = 0.; s.cuts = 0; s.skw = 1.; s.b = s.a.copy(); s.t0 = 0.
    def told(s, t): return np.array(s.S['told'](t), float).reshape(-1, 3)
    def pose(s, t): return np.array(s.S['pose'](t), float).reshape(-1, 3)
    def dq(s, X, ta, tb):                               # corners' shift from ta to tb, starting at X
        M = s.M; r = s.S.get('roll'); e = r(tb)-r(ta) if r else np.zeros(s.nb); X0 = M.X; M.X = X; D = M.glide([(X[v]-z[:2])@run.rot(y[2]-z[2]+a).T+y[:2] for v, z, y, a in zip(M.bv, s.pose(ta), s.pose(tb), e)]); M.X = X0; return D
    def rebuild(s, F, t):                              # best fit of everything alive on a new mesh, bodies where they are now
        s.q = s.pose(t); s.t = t; N = s.build(); X, Y = s.M.small(), N.small(); r = np.sqrt(rm.bary(X)[1])[:, None, None]; A = np.concatenate([f/r for f in F]+[u for _, u in s.good], 2); P, miss, pr = rm.project(X, A, Y); r = np.sqrt(rm.bary(Y)[1])[:, None, None]; m = len(F)
        s.good = [(z, P[..., 2*(m+i):2*(m+i)+2]) for i, (z, _) in enumerate(s.good)]; s.M = N; s.age = 0; return [P[..., 2*i:2*i+2]*r for i in range(m)]
    def carry(s, F, ta, tb, con=False):
        """moves the mesh from ta to tb, in as many pieces as it bears, and carries F (half-densities) along"""
        t = ta; h = tb-ta; f0 = 0.; w0 = 0.
        while t < tb-1e-12:
            h = min(h, tb-t); D = s.dq(s.M.X, t, t+h); sk = s.M.skew(s.M.X+D)
            if sk > s.sk and s.age: F = s.rebuild(F, t); continue
            if sk > 3: h /= 2; assert h > 1e-5; s.cuts += 1; continue
            s.skw = float(sk); X1 = s.M.X+D; o = s.one(F, s.M.X, X1, t, t+h, con and ta)
            if con is not False: F, f, w = o; f0 = f0+f*h/(tb-ta); w0 += w
            else: F = o
            s.M.X = X1; t += h; s.age += 1
        return (F, f0, w0) if con is not False else F
    def one(s, F, Xa, Xb, ta, tb, con=False):
        """F: half-densities to carry. Best continuous field first, then centred steps of the skew transport"""
        M = s.M; tm = (ta+tb)/2; Xm = (Xa+Xb)/2; Z = M.small(Xm); Gb, A = rm.bary(Z); rA = np.sqrt(A)[:, None, None]; XN = M.nodes(Xm); w = ((M.nodes(Xb)-M.nodes(Xa))/(tb-ta))[M.G]; g = s.good
        ue = np.zeros_like(w) if not g else (g[-1][1] if len(g) < 2 else g[-1][1]+(tm-g[-1][0])/(g[-1][0]-g[-2][0])*(g[-1][1]-g[-2][1])); W = np.zeros((M.N, 2)); q, V = s.pose(tm), s.told(tm)
        for i, v in enumerate(M.bn): y = XN[v]-q[i, :2]; W[v] = V[i, :2]+V[i, 2]*np.stack([-y[:, 1], y[:, 0]], 1)
        on = M.on[M.G]; ue = np.where((on > 0)[..., None], W[M.G], ue); c = (ue-w)*(1. if s.S['rho'] else 0.)
        if con is not False: return s.euler(F, c, Gb, A, rA, XN, tm, con, tb-ta)
        G = np.einsum('qik,ekc->eqic', D5, Gb); cq = np.einsum('qi,eic->eqc', N5, c); u = np.einsum('eqic,eqc->eqi', G, cq); C = np.einsum('q,e,eqj,qi->eij', W5, A, u, N5); C = C if s.fault == 'noskew' else .5*(C-C.transpose(0, 2, 1))
        Me = A[:, None, None]*MH; I = np.repeat(M.G, 6, 1).ravel(); J = np.tile(M.G, (1, 6)).ravel(); mat = lambda K: sp.csr_matrix((K.ravel(), (I, J)), (M.N, M.N)); f = np.concatenate(F, 2); b = np.einsum('ij,ejk->eik', MH, f)*rA; B = np.stack([np.bincount(M.G.ravel(), b[..., k].ravel(), M.N) for k in range(b.shape[2])], 1)
        h = (tb-ta)/s.sub; Mm = mat(Me); sm = Sol(Mm); v = sm(B); sm.free(); st = Sol(mat(Me+h/2*C)); H = mat(Me-h/2*C)
        for _ in range(s.sub): v = st(H@v)
        st.free(); o = v[M.G]*rA; s.pl += s.E(F[0])-s.E(o[..., :2]); o = o*(1+float(s.fault[4:])) if s.fault[:4] == 'gain' else o; return [o[..., 2*k:2*k+2] for k in range(len(F))]
    def saddle(s, al, mu, c, h, Gb, A, rA, XN, q, V):   # (al*rho*mass + friction + transport) u + volume = al*rho*h, walls at V
        M, ro = s.M, s.S['rho']; pen = 1e4*s.S['mu']+200*ro*al; K, B = rm.elems(Gb, A, np.full(M.ns, float(mu)), al*ro, ro, pen, c, N5, D5, W5, rm.DV, rm.MP); Af = sp.csr_matrix((np.bincount(M.inv, K.ravel()[M.k]), M.ci, M.ip), (len(M.free),)*2); s.asym = float(abs(Af-Af.T).max()/abs(Af).max()); sol = rm.Pardi(Af); mode = np.zeros((2*M.N, 3*s.nb))
        for i, v in enumerate(M.bn): y = XN[v]-q[i, :2]; mode[v, 3*i] = 1; mode[v+M.N, 3*i+1] = 1; mode[v, 3*i+2] = -y[:, 1]; mode[v+M.N, 3*i+2] = y[:, 0]
        if isinstance(h, list): z = [s.inner(x, v, sol, K, B, Af, mode, al, rA, A, pen) for x, v in zip(h, V)]; sol.free(); return z
        o = s.inner(h, V, sol, K, B, Af, mode, al, rA, A, pen); sol.free(); return o
    def inner(s, h, V, sol, K, B, Af, mode, al, rA, A, pen):
        M, ro = s.M, s.S['rho']; U = mode@V.ravel(); T = lambda e: np.bincount(M.I.ravel(), e.ravel(), 2*M.N); hh = np.einsum('ij,ejc->eic', MH, h)*(al*ro*rA); F = T(np.concatenate([hh[..., 0], hh[..., 1]], 1)); p = np.zeros((M.ns, 3)); last = np.inf
        for its in range(40):
            e = U[M.I]; r = F-T(np.einsum('eij,ej->ei', K, e))+T(np.einsum('evi,ev->ei', B, p)); du = sol(r[M.free]); U[M.free] += du; e = U[M.I]; div = np.einsum('evi,ei->ev', B, e); p -= pen*A[:, None]*(div@rm.MP); z = abs(du).max()/max(1e-300, abs(U).max())
            if its and (z < 1e-8 or (its > 2 and z > .5*last)): break
            last = z
        r = T(np.einsum('eij,ej->ei', K, U[M.I]))-T(np.einsum('evi,ev->ei', B, p+pen*A[:, None]*(div@rm.MP)))-F; s.its = its+1; un = U[M.I].reshape(M.ns, 2, 6).transpose(0, 2, 1); return un, -(mode.T@r)
    def euler(s, F, c, Gb, A, rA, XN, tm, ta, h):       # transport WITH pressure, centred: solve at the middle, walls at the field's own old speed, then twice the middle minus the old
        V = [s.told(ta-i*s.dt) for i in range(len(F))]; z = s.saddle(2/h, 0., c, F, Gb, A, rA, XN, s.pose(tm), V); return [2*u*rA-a for (u, _), a in zip(z, F)], np.array([f for _, f in z]), 0.
    def solve(s, h, tau, t, keep=True, mu=None):              # the symmetric one. returns half-density, force, work, friction's loss
        M = s.M; X = M.X; Z = M.small(X); Gb, A = rm.bary(Z); rA = np.sqrt(A)[:, None, None]; q, V = s.pose(t), s.told(t); un, f = s.saddle(1/tau, s.S['mu'] if mu is None else mu, np.zeros((M.ns, 6, 2)), h, Gb, A, rA, M.nodes(X), q, V); s.sy = s.asym
        g = np.einsum('eqic,eid->eqcd', np.einsum('qik,ekc->eqic', D5, Gb), un); sy = g+g.transpose(0, 1, 3, 2); d = .5*s.S['mu']*np.einsum('e,q,eqcd->', A, W5, sy**2)
        if keep: s.good = (s.good+[(t, un)])[-2:]
        return un*rA, f, -float(f@V.ravel()), d
    def step(s):
        dt, t0 = s.dt, s.t0; t1 = t0+dt; ru = s.rule; tm = t0+dt/2; s.pl = 0.; e0 = s.E(s.a); G0 = s.Gn(s.a, s.b) if ru[:3] == 'BDF' else e0; W = D = 0.; FF = {}
        if ru == 'BEo' or (ru == 'BDF' and s.n == 0):
            h, = s.carry([s.a], t0, t1); a, f, w, d = s.solve(h, dt, t1); W, D = w*dt, d*dt; FF[t1] = f; s.b = h; s.a = a
            if ru == 'BDF': G0 = s.Gn(a, h)-(W-D)       # the rule's own energy starts here
        elif ru == 'BEc':
            (h,), f0, _ = s.carry([s.a], t0, t1, con=t0); a, f, w, d = s.solve(h, dt, t1); W, D = w*dt-dt*float(f0[0]@s.told(t0).ravel()), d*dt; FF[t1] = f+f0[0]; s.a = a
        elif ru == 'BDF':
            h, b = s.carry([s.a, s.b], t0, t1); a, f, w, d = s.solve((2*h-.5*b)/1.5, dt/1.5, t1); W, D = w*dt, d*dt; FF[t1] = f; s.a, s.b = a, h
        elif ru == 'BDFc' and (s.n == 0 or -1e-6 < t0-s.again < 1.5*dt):   # start, or start again when the walls' told speed jumps
            (h,), f0, _ = s.carry([s.a], t0, t1, con=t0); a, f, w, d = s.solve(h, dt, t1); W, D = w*dt, d*dt; FF[t1] = f+f0[0]; s.b = h; s.a = a; s.fh = f0[0]; G0 = s.Gn(a, h)-(W-D)
        elif ru == 'BDFc':                              # two old flows carried WITH pressure. the old one brings the push of its earlier carry along
            (h, b), f0, _ = s.carry([s.a, s.b], t0, t1, con=t0); a, f, w, d = s.solve((2*h-.5*b)/1.5, dt/1.5, t1); W, D = w*dt-dt*float((1.5*f0[0]-.5*f0[1])@s.told(t0).ravel()), d*dt; FF[t1] = f+2*f0[0]-.5*(f0[1]+s.fh); s.fh = f0[0]; s.a, s.b = a, h
        elif ru == 'SD':
            tg = t0+GA*dt; h, = s.carry([s.a], t0, tg); a, f1, w1, d1 = s.solve(h, GA*dt, tg, keep=False); h, = s.carry([RR*a-(RR-1)*h], tg, t1); s.a, f2, w2, d2 = s.solve(h, GA*dt, t1); W, D = dt*((1-GA)*w1+GA*w2), dt*((1-GA)*d1+GA*d2); FF[tg] = f1; FF[t1] = f2; s.mean = (1-GA)*f1+GA*f2
        elif ru == 'RS':
            h, = s.carry([s.a], t0, tm); a, f1, w1, d1 = s.solve(h, dt/2, tm, keep=False); h, g = s.carry([h, a], tm, t1); c, fc, wc, dc = s.solve(h, dt, t1, keep=False); a, f2, w2, d2 = s.solve(g, dt/2, t1, keep=False)
            s.a = 2*a-c; FF[t1] = 2*f2-fc; W, D = dt*(w1+w2-wc), dt*(d1+d2-dc); s.good = (s.good+[(t1, s.a/np.sqrt(rm.bary(s.M.small())[1])[:, None, None])])[-2:]
        elif ru == 'RE':
            h, = s.carry([s.a], t0, tm); a, f, w, d = s.solve(h, dt/2, tm); W, D = w*dt, d*dt; FF[tm] = f; s.a, = s.carry([2*a-h], tm, t1)
        elif ru == 'RP':                                # reflect with mass and volume only at the middle, then the whole friction at the end
            h, = s.carry([s.a], t0, tm); a, f1, w1, _ = s.solve(h, dt/2, tm, keep=False, mu=0.); h, = s.carry([2*a-h], tm, t1); s.a, f2, w2, d = s.solve(h, dt, t1); W, D = (w1+w2)*dt, d*dt; FF[t1] = f1+f2
        s.t = s.t0 = t1; s.n += 1; e1 = s.E(s.a); G1 = s.Gn(s.a, s.b) if ru[:3] == 'BDF' else e1; q = s.pose(t1); X = s.M.X
        off = max(abs(np.hypot(*(X[v]-q[i, :2]).T).max()-np.hypot(*s.S['shapes'][i].T).max()) for i, v in enumerate(s.M.bv)); assert off < 1e-6, ('body not where told', off)
        r = dict(t=t1, F={'%.7f' % k: v.tolist() for k, v in FF.items()}, E=e1, dE=e1-e0, own=G1, work=W, diss=D, up=G1-G0+D-W, up_plain=e1-e0+D-W, proj=s.pl, sym=s.sy, n=len(s.M.free), its=s.its, bad=Sol.bad, skew=s.skw, cuts=s.cuts, nreb=s.nreb)
        if ru == 'SD': r['mean'] = s.mean.tolist()
        return r
def main(out, kw):
    k = dict(kw); S = scn.scene(k.pop('scene'), k); dt = float(k.pop('dt')); T = float(k.pop('T', S.get('T', 1.))); geo = dict(S.get('geo', {})); geo.update({z[2:]: float(k.pop(z)) for z in list(k) if z.startswith('g_')}); rule = k.pop('rule'); f = float(k.pop('f', 1)); sub = int(k.pop('sub', 4)); again = float(k.pop('again', -1)); fault = k.pop('fault', ''); assert not k, k
    m = R(S, dt, rule, sub, fault, f=f, geo=geo); m.again = again; res = dict(args=kw, rows=[]); t0 = time.time(); n = int(round(T/dt))
    for i in range(n):
        t2 = time.time(); r = m.step(); r['sec'] = time.time()-t2; res['rows'].append(r); res['rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
        if i < 3 or i % max(1, n//8) == 0 or i == n-1: print(rule, '%.5f' % r['t'], {a: np.round(b, 3).tolist() for a, b in r['F'].items()}, 'E %.4g up %.1e plain %.1e work %.2e diss %.2e proj %.1e sym %.0e' % (r['E'], r['up'], r['up_plain'], r['work'], r['diss'], r['proj'], r['sym']), 'n', r['n'], 'its', r['its'], 'bad', r['bad'], 'reb', r['nreb'], '%.1fs' % r['sec'], round(time.time()-t0), 's', flush=True)
        if i % 20 == 0 or i == n-1: json.dump(res, open(out, 'w'))
if __name__ == '__main__': main(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))
