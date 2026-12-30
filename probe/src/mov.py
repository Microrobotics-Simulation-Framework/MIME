"""Soft, rigid, told and welded bodies in one march, through any form (march.py). Time rule of R7CRR for flow and for places alike; see STEP below.
python mov.py CASE OUT dt=.05 form=str h=1 [fault=1] ...      scenes: soft_scenes.py
STEP (from t, places x0, flow u0; g1 = (1-e) dt/2, g2 = e dt, e = 1/4):
 1. everything rides u0's carrying flow for g1: places x*, end speed f. Solve there: density/g1 with the old speed brought along; rubber: energy of the place x* + g1 (u1 - f), i.e. slopes F* + g1 (grad u1 - grad f) F*.
 2. rides 2 u1 - u0 for g1 + g2: places x*, end speed f. Solve there: density/g2 with 2 u1 - w1; rubber: energy of x* + g2 (u2 - f).
 3. the soft body's places are put right: x = x* + g2 (u2 - f); the flow is read through the same small shift ever after (Shift), so that flow and places agree.
WHAT IS STORED for a soft body: the places x of a set of its own points (rest grid), nothing else; its strain is the slope of place by rest place. fault=1: the strain is forgotten each step (control)."""
import sys, json, time, math, numpy as np, march as W, soft_scenes as Z
from scipy.interpolate import RectBivariateSpline
a = dict(dt='.05', e='.25', form='str', h='1', look='0', n='', fault='0', nodes='')
class Grid:
    """polynomials on the rest rectangle through (n, m) Lobatto points"""
    def __init__(s, h, n, m):
        s.h = h; s.z = [-np.cos(np.pi*np.arange(k)/(k-1)) for k in (n, m)]; s.w = [np.r_[.5, np.ones(k-2), .5]*(-1.)**np.arange(k) for k in (n, m)]; s.n = (n, m); s.X = np.stack([v.ravel() for v in np.meshgrid(s.z[0]*h[0], s.z[1]*h[1], indexing='ij')], 1); s.D = []
        for z, w, L in zip(s.z, s.w, h): d = z[:, None]-z; np.fill_diagonal(d, 1); D = w/w[:, None]/d; np.fill_diagonal(D, 0); np.fill_diagonal(D, -D.sum(1)); s.D.append(D/L)
    def base(s, X):
        o = []
        for z, w, x in zip(s.z, s.w, (X/s.h).T): d = x[:, None]-z; hit = abs(d) < 1e-14; d[hit] = 1; q = w/d; q /= q.sum(1)[:, None]; r = hit.any(1); q[r] = hit[r]; o.append(q)
        return o
    def slopes(s, f): g = f.reshape(*s.n, -1); return np.stack([np.einsum('ik,kjc->ijc', s.D[0], g), np.einsum('jk,ikc->ijc', s.D[1], g)], -1).reshape(len(f), -1, 2)      # (points, comp, rest direction)
    def at(s, f, B): return np.einsum('pi,pj,ijc->pc', *B, f.reshape(*s.n, -1), optimize=True)
class Soft:
    def __init__(s, b, nodes): s.b = b; s.g = Grid(np.array(b['h']), *nodes); s.x = s.g.X@W.rot(b['th']).T+b['c']; s.start = s.x.copy()
    def outline(s, x, step=.2):
        h = s.g.h; o = []
        for p, q in zip(Z.rect(h), np.roll(Z.rect(h), -1, 0)): k = max(1, math.ceil(np.hypot(*(q-p))/step)); o.append(p+(q-p)*(np.arange(k)/k)[:, None])
        return s.g.at(x, s.g.base(np.concatenate(o)))
    def pose(s, x, v=None):
        """best rigid place (and motion)"""
        B, w = s.quad(); c = w@s.g.at(x, B)/w.sum(); X = s.g.X; F = s.mean(x); t = math.atan2(F[1, 0]-F[0, 1], F[0, 0]+F[1, 1]); q = np.r_[c, t]
        if v is None: return q
        V = w@s.g.at(v, B)/w.sum(); y = s.g.at(x, B)-c; u = s.g.at(v, B)-V; return q, np.r_[V, w@(y[:, 0]*u[:, 1]-y[:, 1]*u[:, 0])/(w@(y**2).sum(1))]
    def quad(s):
        if not hasattr(s, 'q'): z, w = np.polynomial.legendre.leggauss(12); A, B = np.meshgrid(z*s.g.h[0], z*s.g.h[1], indexing='ij'); s.q = s.g.base(np.stack([A.ravel(), B.ravel()], 1)), np.outer(w, w).ravel()*s.g.h[0]*s.g.h[1]
        return s.q
    def mean(s, x): B, w = s.quad(); return (w@s.g.at(s.g.slopes(x).reshape(len(x), 4), B)/w.sum()).reshape(2, 2)
    def rest(s, x, y):
        """rest places of the places y, body at x"""
        if not len(y): return np.zeros((0, 2))
        q = s.pose(x); X = np.clip((y-q[:2])@W.rot(q[2]), -s.g.h, s.g.h); S = np.concatenate([x, s.g.slopes(x).reshape(len(x), 4)], 1)
        for _ in range(12):
            z = s.g.at(S, s.g.base(X)); r = z[:, :2]-y; J = z[:, 2:].reshape(-1, 2, 2); d = np.linalg.solve(J, r[:, :, None])[:, :, 0]; X = np.clip(X-d, -s.g.h*1.02, s.g.h*1.02)
            if abs(d).max() < 1e-12: break
        return X
class Shift:
    """the small shift y = x + d(x) of the whole room after a solve, on a grid; inv(y) = x"""
    def __init__(s, d, room, m=.04):
        n = [int(round(L/m)) for L in room]; g = [np.linspace(0, L, k+1) for L, k in zip(room, n)]; X = np.stack([v.ravel() for v in np.meshgrid(*g, indexing='ij')], 1); D = W.pmap(d, X, 2000).reshape(n[0]+1, n[1]+1, 2); s.f = [RectBivariateSpline(*g, D[:, :, k], kx=3, ky=3) for k in (0, 1)]; s.most = float(abs(D).max()); k = int(np.hypot(D[:, :, 0], D[:, :, 1]).argmax()); s.spot = X[k].round(2).tolist()
    def inv(s, y):
        x = y.copy()
        for _ in range(6): x = y-np.stack([f.ev(x[:, 0], x[:, 1]) for f in s.f], 1)
        return x
class Flow(W.Flow):
    pre = None
    join = ()
    def at(s, X):
        if s.pre is None: return super().at(X)
        o = np.zeros((len(X), 2)); todo = ((X > 0) & (X < s.room)).all(1)
        for b, P in enumerate(s.P):
            if s.hard[b]: m = W.inpoly(X, P); o[m] = W.rigid(s.U[b], X[m]-s.q[b, :2]); todo &= ~m
        i = np.flatnonzero(todo)
        if len(i): r = s.f.rows(s.pre.inv(X[i])); o[i, 0] = r[0]@s.c; o[i, 1] = r[1]@s.c
        return o
def run(case, out, kw):
    o = {k: v for k, v in kw.items() if k not in a}; a.update({k: v for k, v in kw.items() if k in a}); opt = {k: tuple(map(float, v.split(','))) if ',' in v else int(v) if k in ('depth', 'nq', 'ramps', 'cap', 'ng') else float(v) for k, v in o.items()}
    dt, e, h, look = (float(a[k]) for k in ('dt', 'e', 'h', 'look')); sc = Z.C[case]; B = sc['bodies']; nb = len(B); rho = sc['rho']; room = np.array(Z.ROOM); g1, g2 = (1-e)*dt/2, e*dt; n = int(a['n'] or round(sc['T']/dt)); t0 = time.time(); Flow.join = [(i, b['on']) for i, b in enumerate(B) if b['kind'] == 'head']; kind = [b['kind'] for b in B]; hard = np.array([k != 'soft' for k in kind]); tl = [i for i in range(nb) if kind[i] == 'told']; rb = np.array([0. if k == 'told' else b['rb'] for b, k in zip(B, kind)]); weld = [(b['on'], i) for i, b in enumerate(B) if kind[i] == 'head']
    S = {i: Soft(b, tuple(map(int, a['nodes'].split(','))) if a['nodes'] else [max(7, int(math.ceil(z/.075))+1) for z in b['h']]) for i, b in enumerate(B) if kind[i] == 'soft'}; area = [4*b['h'][0]*b['h'][1] for b in B]; spin = [A*(b['h'][0]**2+b['h'][1]**2)/3 for A, b in zip(area, B)]
    hold = {}                                      # a tail's points on its head's side ride with the head to the last digit
    for i, k_ in weld: y = (S[i].x-B[k_]['c'])@W.rot(B[k_]['th']); on = np.flatnonzero((abs(y) < np.array(B[k_]['h'])+1e-9).all(1)); hold.setdefault(i, []).append((k_, on, y[on]))
    def pin(q, x):
        for i in hold:
            for k_, on, y in hold[i]: x[i][on] = y@W.rot(q[k_, 2]).T+q[k_, :2]
        return x
    P_ = lambda i, q, x: S[i].outline(x[i]) if i in S else Z.rect(B[i]['h'])@W.rot(q[i, 2]).T+q[i, :2]
    def geo(q, x): return [P_(i, q, x) for i in range(nb)]
    def wish(t):                                   # inverse square of the rest stretch at rest places X of body b, and the push
        l = sc.get('law')
        def A2(i, X):
            if not l or l['b'] != i: return np.ones((len(X), 2))
            k, c, s_ = Z.wave(l, t); z = 1-2*(c*np.cos(k*X[:, 0])+s_*np.sin(k*X[:, 0]))*X[:, 1]; return np.stack([1/z, z], 1)
        return A2
    def solve(q, x, g, w, t, Fc):
        """bodies at q (rigid) / x (soft nodes); Fc[i]: slopes of place wanted less g grad u F*, at nodes"""
        al = rho/g; P = geo(q, x); f = W.FORMS[a['form']]([dict(poly=p, mu=None if hd else 1., th=z[2]) for p, z, hd in zip(P, q, hard)], room, al, h, look, **dict(opt, **({'welds': weld} if weld else {}))); X_, tg = f.x, f.tag; ws = W.pmap(w, X_, 1500); D = {}; A2 = wish(t)
        for i, z in S.items():
            m = np.flatnonzero(tg == i); X = z.rest(x[i], X_[m]); Bs = z.g.base(X); Fs = z.g.at(z.g.slopes(x[i]).reshape(-1, 4), Bs).reshape(-1, 2, 2); D[i] = (m, Fs, z.g.at(Fc[i].reshape(-1, 4), Bs).reshape(-1, 2, 2), A2(i, X), X)
        def more(k, x_, tg_, r, wt):
            A, b = [], []
            for i, (m, Fs, Fq, a2, X) in D.items():
                j = np.searchsorted(m, k); j = np.minimum(j, max(len(m)-1, 0)); on = (m[j] == k) if len(m) else np.zeros(len(k), bool)
                if not on.any(): continue
                j = j[on]; G = B[i]['G']; P1 = W.sp.csr_matrix((np.ones(len(j)), (np.arange(len(j)), np.flatnonzero(on))), (len(j), len(k)))
                for c in (0, 1):
                    for q_ in (0, 1): s1 = np.sqrt(wt[on]*g*G*a2[j, q_]); A.append(W.sp.diags(s1*Fs[j, 0, q_])@(P1@r[2+2*c])+W.sp.diags(s1*Fs[j, 1, q_])@(P1@r[3+2*c])); b.append(np.sqrt(wt[on]*G/g*a2[j, q_])*Fq[j, c, q_])
            return (A, b) if A else None
        push = sc.get('push')
        def loads(x_, tg_):
            r = [np.zeros((len(x_), 2))]
            if push: 
                i = push['b']; on = tg_ == i
                r[0][on] = push['f0']*Z.g(sc, t)*(np.array(push['a'])+S[i].rest(x[i], x_[on])@np.array(push['A']).T)
            for i in tl:
                m = (tg_ == i)*1.; y = x_-q[i, :2]; r += [np.stack([m/area[i], 0*m], 1), np.stack([0*m, m/area[i]], 1), np.stack([-y[:, 1], y[:, 0]], 1)*(m/spin[i])[:, None]]
            return r
        C, F, inf = W.minimum(f, np.r_[rb*al, al], np.r_[np.zeros(nb), 1.], ws, loads, more=more); c = C[:, 0]+C[:, 1]; lam = np.zeros(0)
        if tl: G = F[:, 2:].T@C[:, 2:]; lam = np.linalg.solve(G, np.concatenate([Z.rate(B[i], t) for i in tl])-F[:, 2:].T@c); c = c+C[:, 2:]@lam
        hd = [i for i in range(nb) if hard[i]]; U = np.zeros((nb, 3))
        for i in hd:                               # a rigid part's motion, read at two of its places
            y = q[i, :2]+np.array([[0., 0], [.1, 0]])@W.rot(q[i, 2]).T; r = f.rows(y); v = np.stack([r[0]@c, r[1]@c], 1); d = y[1]-y[0]; U[i] = np.r_[v[0], (d[0]*(v[1]-v[0])[1]-d[1]*(v[1]-v[0])[0])/(d@d)]
        fl = Flow(f, c, q, U, P, hard, room)
        for i in S: U[i] = S[i].pose(x[i], fl.at(x[i]))[1]
        fl = Flow(f, c, q, U, P, hard, room); return fl, U, -lam, dict(inf, pts=len(X_), worst=float(min([np.linalg.det(D[i][1]).min() for i in D] or [1.])), most=float(max([np.linalg.det(D[i][1]).max() for i in D] or [1.])))
    q0 = np.array([Z.pose(b, 0.) if k == 'told' else [*b['c'], b['th']] for b, k in zip(B, kind)], float); x0 = {i: z.x for i, z in S.items()}; ar = lambda q, x, i: q[i]
    F0 = Flow(None, None, q0, np.zeros((nb, 3)), geo(q0, x0), hard, room); U0 = np.zeros((nb, 3)); res = dict(case=case, args=dict(a, **o), rows=[])
    def go(f, V, q, x, g, t):
        """ride f(X, tau) for g: new places of all; f is the carrying flow with bodies moving at V"""
        x2 = {i: W.ride(x[i], f, 0., g, back=False) for i in S}; q2 = q+g*V
        for i in tl: q2[i] = Z.pose(B[i], t)
        return q2, pin(q2, x2)
    for k in range(1, n+1):
        t = (k-1)*dt; soft0 = lambda q, x: np.array([S[i].pose(x[i]) if i in S else q[i] for i in range(nb)])
        V1 = U0.copy()
        for i in tl: V1[i] = (Z.pose(B[i], t+g1)-Z.pose(B[i], t))/g1
        mv0 = lambda X, tau: F0.moved(X, q0+tau*V1, V1); q1, x1 = go(mv0, V1, q0, x0, g1, t+g1); w1 = lambda X: F0.at(W.ride(X, mv0, g1, g1)); f1 = {i: mv0(x1[i], g1) for i in S}
        grad = lambda i, v: S[i].g.slopes(v)
        x1s = x1 if a['fault'] == '0' else {i: S[i].start for i in S}
        F1, U1, fo1, s1 = solve(np.array([[*S[i].pose(x1[i])] if i in S else q1[i] for i in range(nb)]), x1, g1, w1, t+g1, {i: grad(i, x1s[i])-g1*grad(i, f1[i]) for i in S})
        q1 = F1.q; G = g1+g2; V2 = 2*U1-U0
        for i in tl: V2[i] = (Z.pose(B[i], t+dt)-Z.pose(B[i], t+g1))/G
        mid = lambda X, tau: 2*F1.moved(X, q1+tau*V2, V2)-F0.moved(X, q1+tau*V2, V2); q2, x2 = go(mid, V2, q1, x1, G, t+dt); f2 = {i: mid(x2[i], G) for i in S}; V2e = V2.copy(); qe = q1+G*V2
        def w2(X): Y = W.ride(X, mid, G, G); return 2*F1.at(Y)-w1(Y)
        x2s = x2 if a['fault'] == '0' else {i: S[i].start for i in S}; q2p = np.array([[*S[i].pose(x2[i])] if i in S else q2[i] for i in range(nb)])
        F2, U2, fo2, s2 = solve(q2p, x2, g2, w2, t+dt, {i: grad(i, x2s[i])-g2*grad(i, f2[i]) for i in S})
        # the places put right
        end = lambda X: 2*F1.moved(X, qe, V2)-F0.moved(X, qe, V2); free = np.array([z != 'told' for z in kind]); d = lambda X: g2*(F2.at(X)-end(X)); sh = Shift(d, room); y_ = np.array([sh.spot]); look_ = dict(new=float(np.hypot(*F2.at(y_)[0])), end=float(np.hypot(*end(y_)[0])), f1=float(np.hypot(*F1.at(y_)[0])), way=[float(W.way(y_, p_)[0][0]) for p_ in F2.P], pt=float(np.hypot(*(F2.f.x-y_[0]).T).min())); x3 = {i: x2[i]+g2*(F2.at(x2[i])-f2[i]) for i in S}; q3 = F2.q.copy()
        for i in range(nb):
            if hard[i] and free[i]: q3[i] += g2*(U2[i]-V2[i])
        pin(q3, x3)
        for i in S: q3[i] = S[i].pose(x3[i])
        F0 = Flow(F2.f, F2.c, q3, U2, geo(q3, x3), hard, room); F0.pre = sh; F0.k = F2.k; q0, x0, U0 = q3, x3, U2; Fm = (1-e)*fo1+e*fo2; row = dict(t=t+dt, F=Fm.tolist(), shift=sh.most, spot=sh.spot, look=look_, s1=s1, s2=s2, b={}); El = 0.; A2 = wish(t+dt)
        for i in range(nb):
            if i in S:
                z = S[i]; Bq, wq = z.quad(); Fg = z.g.at(z.g.slopes(x3[i]).reshape(-1, 4), Bq).reshape(-1, 2, 2); h12 = np.polynomial.legendre.leggauss(12)[0]; X = np.stack([v.ravel() for v in np.meshgrid(h12*z.g.h[0], h12*z.g.h[1], indexing='ij')], 1); a2 = A2(i, X); El += .5*B[i]['G']*float(wq@((Fg**2).sum(1)*a2).sum(1)-2*wq.sum()-2*wq@np.log(np.linalg.det(Fg))); v3 = F2.at(x2[i]); pb = z.g.base(Z.PROBE*z.g.h)
                r_ = F2.f.rows(z.g.at(x2[i], Bq)); F2g = z.g.at(z.g.slopes(x2[i]).reshape(-1, 4), Bq).reshape(-1, 2, 2); gx_ = np.stack([np.stack([r_[2]@F2.c, r_[3]@F2.c], 1), np.stack([r_[4]@F2.c, r_[5]@F2.c], 1)], 1)@F2g; gI = z.g.at(z.g.slopes(F2.at(x2[i])).reshape(-1, 4), Bq).reshape(-1, 2, 2); tip = X[:, 0] > .8*z.g.h[0]; rms = lambda v, m_: float(np.sqrt(wq[m_]@(v[m_]**2).sum((1, 2)))); al_ = tip | True; row['gap'] = [rms(gx_-gI, tip)/max(rms(gx_, tip), 1e-300), rms(gI, tip)/max(rms(gx_, tip), 1e-300), rms(gx_-gI, al_)/max(rms(gx_, al_), 1e-300), rms(gI, al_)/max(rms(gx_, al_), 1e-300)]
                row['b'][i] = dict(c=q3[i, :2].tolist(), v=U2[i, :2].tolist(), F=z.mean(x3[i]).ravel().tolist(), P=(z.g.at(x3[i], pb)-z.g.at(z.start, pb)).tolist(), det=[float(np.linalg.det(Fg).min()), float(np.linalg.det(Fg).max())])
            else: row['b'][i] = dict(c=q3[i, :2].tolist(), v=U2[i, :2].tolist(), th=float(q3[i, 2]))
        row['E'] = El; res['rows'].append(row); print('%.4f' % (t+dt), {i: np.round(np.r_[z['c'], z['v']], 5).tolist() for i, z in row['b'].items()}, 'E %.5g' % El, 'F', np.round(Fm, 3).tolist(), 'shift %.1e at %s' % (sh.most, sh.spot), {k_: np.round(v_, 4).tolist() for k_, v_ in look_.items()}, 'det', [np.round(z['det'], 4).tolist() for z in row['b'].values() if 'det' in z], 'gap', np.round(row.get('gap', []), 3).tolist(), 'n', s2['n'], 'pts', s2['pts'], 'up', s2['up'], round(time.time()-t0), 's', flush=True); json.dump(res, open(out, 'w'))
if __name__ == '__main__': run(sys.argv[1], sys.argv[2], dict(z.split('=') for z in sys.argv[3:]))
