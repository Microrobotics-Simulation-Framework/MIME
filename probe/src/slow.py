"""Slow march (no inertia) of soft round bodies with the roughness law, by the form (who=form) or by triangles (who=ref): the same points in the bodies, the same law, the same time steps, the same mesh of the water's outlines.
python -W ignore slow.py OUT.jsonl case=floor|pair who=form|ref half=0|1 key=val
A step: speeds u from  water + body viscosity + G dt |grad(u) F|^2 / 2 at the bodies' own points + the law at the closeness AT THE END of the step (Newton, kept above 0) + the loads. Then bodies' points, outlines and stretch are carried by u."""
import sys, json, time, math
from att import *; import law, triangle as tr, mine
mine.SOL = 'pardiso'
def ring(R, c0, fine, zone, coarse):               # angles from the contact point c0: fine spacing inside the zone, growing outside
    t = [0.]
    while t[-1] < math.pi: t.append(t[-1]+min(coarse, max(fine, fine+.3*(t[-1]-zone)))/R)
    t = np.array(t); t *= math.pi/t[-1]; a = np.r_[t[:-1], -t[1:][::-1]][:]; a = np.sort(np.mod(a, 2*np.pi)); a = a[np.r_[True, np.diff(a) > 1e-9]]; return R*np.c_[np.cos(a+c0), np.sin(a+c0)]
def edged(V, k, fine, zone, coarse):               # corners V -> outline graded towards the place k
    o = []
    for a, b in zip(V, np.roll(V, -1, 0)):
        L = np.hypot(*(b-a)); e = (b-a)/L; h = lambda t: min(coarse, max(fine, fine+.3*(np.hypot(*(a+e*t-k))-zone))); s = np.clip((k-a)@e, 0, L); t = [0.]
        for u, v in ([(0., s), (s, L)] if 1e-9 < s < L-1e-9 else [(0., L)]):
            z = [u]
            while z[-1] < v: d = h(z[-1]); z.append(z[-1]+min(d, h(min(v, z[-1]+d))))
            z = np.array(z); z = u+(z-u)*(v-u)/(z[-1]-u); t += list(z[1:])
        o.append(a+e*np.array(t[:-1])[:, None])
    return np.concatenate(o)
def bodymesh(P, sz): n = len(P); return _tri(P, np.c_[np.arange(n), (np.arange(n)+1) % n], sz, None)
def _tri(V, S, sz, holes, q='q25'):
    d = dict(vertices=V, segments=S); d |= {'holes': holes} if holes is not None else {}; t = tr.triangulate(d, 'p%sYYa.2' % q); fl = 'rp%sYYa' % q
    for _ in range(40):
        z = t['vertices'][t['triangles']]; ar = mine._ar(z)/2; w = .5*sz(z.mean(1))**2; bad = ar > 1.2*w
        if not bad.any(): break
        n0 = len(ar); u = dict(vertices=t['vertices'], triangles=t['triangles'], segments=t['segments'], triangle_max_area=np.where(bad, np.maximum(w, ar/6), -1.)[:, None]); u |= {'holes': holes} if holes is not None else {}; t = tr.triangulate(u, fl)
        if len(t['triangles']) == n0: break
    p, e = t['vertices'], t['triangles']; assert abs(p[:len(V)]-V).max() < 1e-14; z = p[e]; s = mine._ar(z, 1); e = e[s != 0]; s = s[s != 0]; e[s < 0] = e[s < 0][:, [0, 2, 1]]; return p, e
KG = 1e4
def pro(F): return np.stack([F[:, 0, 0]-F[:, 1, 1], F[:, 0, 1]+F[:, 1, 0]], 1)          # stretch energy G/2 |pro F|^2 = G/2 (|F|^2 - 2 det F)
def push(h, L): x = h/L.s; return L.p0*np.exp(-x)/-np.expm1(-x)
def slope(h, L): x = h/L.s; return L.p0/L.s*np.exp(-x)/np.expm1(-x)**2      # - d push / dh
def store(h, L): return -L.p0*L.s*np.log(-np.expm1(-h/L.s))
class March:
    def __init__(s, o):
        s.o = o; s.who = o['who']; s.L = O(); s.L.s, s.L.p0, s.L.tau = float(o.get('s', .003)), float(o.get('p0', 100)), float(o.get('tau', .1)); s.G = [float(z) for z in o.get('G', '100/100').split('/')]; s.mu = float(o.get('mub', 1)); g = float(o.get('g', .02)); R = float(o.get('R', .6)); q = float(o.get('q', 1)); s.q = q; s.f = float(o.get('f', 1))
        fine, zone, co = .008*q, .22, .07*q
        if o['case'] == 'floor': C = [np.array([4.2, R+g])]; A = [-np.pi/2]; s.G = s.G[:1]
        else: C = [np.array([4.1, 2.9-R-g/2]), np.array([4.1, 2.9+R+g/2])]; A = [np.pi/2, -np.pi/2]
        s.R = R; s.b = []; cor = o['case'] == 'corner'
        if cor: g = float(o.get('g', .02)); y0 = 2.6; rs = .55; C = [np.array([4.1, y0]), np.array([4.1, y0+g])]     # a square standing on its corner (upper) over the flat face of a block (lower)
        for c, a, G in zip(C, A, s.G):
            b = O()
            if cor: P = edged(np.array([[-.8, -1.], [.8, -1.], [.8, 0], [-.8, 0]])+c if a > 0 else np.array([[0, 0], [rs*1.414/2*1.3, rs*1.414/2], [0, 1.414*rs], [-rs*1.414/2*1.3, rs*1.414/2]])+c, c, .0015*q, .012, co)
            else: P = ring(R, a, fine, zone, co)+c
            K = cKDTree(P); sp_ = np.hypot(*(np.roll(P, -1, 0)-P).T); sz = lambda x, K=K, sp_=sp_: (lambda d, i: np.minimum(.14*q, 1.3*sp_[i]+.35*d))(*K.query(x)); b.x, b.e = bodymesh(P, sz); b.no = len(P); r, w = _rule(int(o.get("nb", 3))); v = b.x[b.e]; b.xq = (v[:, None, 0]+np.einsum('qk,ekd->eqd', r, np.stack([v[:, 1]-v[:, 0], v[:, 2]-v[:, 0]], 1))).reshape(-1, 2); b.V = (mine._ar(v)[:, None]*w).ravel(); b.eq = np.repeat(np.arange(len(b.e)), len(w)); b.F = np.broadcast_to(np.eye(2), (len(b.V), 2, 2)).copy(); b.G = G; b.A = b.V.sum(); b.r = r; s.b.append(b)
        s.t = 0.; s.w = None
    def out(s): return [b.x[:b.no] for b in s.b]
    def water(s):
        W = s.out(); V = [np.array([[0, 0], [ROOM[0], 0], ROOM, [0, ROOM[1]]], float)]; S = []; q = s.q
        # floor or walls: nodes below each outline node that is near, so that the film is a strip
        flo = [0., ROOM[0]]
        if s.o['case'] == 'floor': P = W[0]; m = P[:, 1] < .12; flo += list(P[m & (np.gradient(P[:, 0]) > -9), 0])
        flo = np.unique(np.round(flo, 9)); add = []
        for a, b in zip(flo[:-1], flo[1:]):
            h0 = .5*q; n = 1
            if b-a > h0:                           # grade from the near end
                near = b if a == 0. else a; l = b-a; z = [0.]; h = .03*q
                while z[-1] < l: z.append(z[-1]+min(h, h0)); h *= 1.35
                z = np.array(z)*l/z[-1]; add += list((a+z)[1:-1] if near == a else (b-z)[1:-1])
        fl = np.sort(np.r_[flo, add]); edge = lambda n: np.linspace(0, 1, n+1)[1:-1]; nx, ny = [int(np.ceil(z/(.5*q))) for z in ROOM]
        bd = np.r_[np.c_[fl, 0*fl], np.c_[0*edge(ny)+ROOM[0], edge(ny)*ROOM[1]], [[ROOM[0], ROOM[1]]], np.c_[(1-edge(nx))*ROOM[0], 0*edge(nx)+ROOM[1]], [[0, ROOM[1]]], np.c_[0*edge(ny), (1-edge(ny))*ROOM[1]]]
        V = [bd]+W; n = 0; S = []
        for P in V: k = np.arange(len(P)); S.append(np.c_[k, np.roll(k, -1)]+n); n += len(P)
        al = np.concatenate(W+[bd]); sl = np.concatenate([np.hypot(*(np.roll(P, -1, 0)-P).T) for P in W+[bd]]); K = cKDTree(al); sz = lambda x: (lambda d, i: np.minimum(.5*q, 1.4*sl[i]+.4*d))(*K.query(x)); return _tri(np.concatenate(V), np.concatenate(S), sz, np.array([b.xq.mean(0) for b in s.b])), len(bd)
    def loads(s, t):                               # push N on each body (a uniform force), and the holder: a stiff damper that keeps each body from turning and moves it sideways at speed X (0 but in the last part)
        N, X = s.o.get('_sched')(t); f = []; s.hold = []
        for i, b in enumerate(s.b):
            c = (b.V[:, None]*b.xq).sum(0)/b.A; d = b.xq-c; sg = -1. if (len(s.b) == 1 or i == 1) else 1.; f.append(np.c_[0*d[:, 0], 0*d[:, 0]+sg*N/b.A]); J = b.V@(d**2).sum(1)
            s.hold.append([(b.V/b.A, 0*b.V, X*(1. if len(s.b) == 1 else .5 if i == 1 else -.5)), (-b.V*d[:, 1]/J*s.R, b.V*d[:, 0]/J*s.R, 0.)])     # rows: mean sideways speed, turning x radius
        return f
    def step(s, dt):
        L = s.L; W = s.out(); (wp, we), nb = s.water(); prs = law.pairs(W, L.s, ROOM); hh = [p[5] for p in prs]
        s.con = []
        for i in range(len(s.b)): p = min([p for p in prs if p[0] == i], key=lambda p: p[5].min()); w_ = p[4]*np.exp(-(p[5]-p[5].min())/L.s); s.con.append((p[2]*w_[:, None]).sum(0)/w_.sum())
        fb = s.loads(s.t+dt); n = len(prs)
        if s.who == 'form': D, A0, F0, vel, solve_ = s.prep_form(wp, we, prs, dt, fb)
        else: D, A0, F0, vel, solve_ = s.prep_ref(wp, we, nb, prs, dt, fb)
        # Newton on the closeness at the end of the step
        hs = [h.copy() for h in hh]; it = 0; tr0 = []
        for it in range(1, 40):
            rows, rhs = [], 0.
            for p, (Dn, Dt), h, hk in zip(prs, D, hh, hs):
                kn, kd, kt = dt*slope(hk, L), L.tau*slope(h, L), L.tau*push(h, L)/L.s; pk = push(hk, L)-slope(hk, L)*(h-hk)       # push at the end, straightened about hk: pk - kn w
                rows += [(np.sqrt(p[4]*(kn+kd)), Dn), (np.sqrt(p[4]*kt), Dt)]; rhs = rhs+Dn.T@(p[4]*pk)
            rows += [(np.full(1, KG**.5), h_) for h_, _ in s.hr]; rhs = rhs+sum(KG*v*np.asarray(h_.todense()).ravel() for h_, v in s.hr); u = solve_(rows, F0+rhs); wn = [Dn@u for Dn, _ in D]; new = [h+dt*w for h, w in zip(hh, wn)]; err = max(abs(a-b).max() for a, b in zip(new, hs)); al = 1.
            for a, b in zip(new, hs): d = b-a; m = d > .8*b; al = min(al, (.8*b[m]/d[m]).min() if m.any() else 1.)
            hs = [b+al*(a-b) for a, b in zip(new, hs)]; tr0.append(err)
            if al == 1. and (err < 1e-7*L.s or it > 5 and err < 1e-2*L.s and err > .3*tr0[-2]): break       # done, or only rounding is left (printed)
        wt = [Dt@u for _, Dt in D]; o = dict(t=s.t+dt, dt=dt, it=it, conv=err, gmin0=float(min(h.min() for h in hh)))
        E0 = s.energy(prs); q_ = vel(u); wv = s.visc(u); hf = [(KG*(v-float((h_@u)[0])), float((h_@u)[0])) for h_, v in s.hr]; work = dt*sum(f*w for f, w in hf); o['hold'] = [f for f, _ in hf]
        lawf = [float(sum((p[4]*(push(h_, L)+0*w)).sum() for p, h_, w in zip(prs, hs, wn) if p[0] == i)) for i in range(len(s.b))]; o['law'] = 2*lawf[0] if len(s.b) > 1 else lawf[0]; o['lawd'] = float(sum((p[4]*L.tau*slope(h, L)*w).sum() for p, h, w in zip(prs, hh, wn) if p[0] == 0))*(2 if len(s.b) > 1 else 1); o['lawt'] = float(sum((p[4]*L.tau*push(h, L)/L.s*w).sum() for p, h, w in zip(prs, hh, wt) if p[0] == 0))*(2 if len(s.b) > 1 else 1)
        dis = dt*(wv+float(sum((p[4]*(L.tau*slope(h, L)*a*a+L.tau*push(h, L)/L.s*b*b)).sum() for p, h, a, b in zip(prs, hh, wn, wt)))); I = np.eye(2)
        # law-weighted closing and sliding speed of the faces
        wg = [p[4]*slope(h, L) for p, h in zip(prs, hh)]; S_ = sum(z.sum() for z in wg); o['vn'] = float(sum((z*w).sum() for z, w in zip(wg, wn))/S_); o['vt'] = float(sum((z*w).sum() for z, w in zip(wg, wt))/S_); o['hw'] = float(sum((z*h).sum() for z, h in zip(wg, hh))/S_)
        for b, f, (uq, Lq, uo) in zip(s.b, fb, q_): work += dt*float((b.V[:, None]*f*uq).sum()); b.xq = b.xq+dt*uq; b.F = np.linalg.solve(I-dt/2*Lq, (I+dt/2*Lq)@b.F); b.x = b.x+dt*uo
        if min(abs(s.t+dt-T) for T in s.o['_ev']) < 1e-6: p = prs[0]; k = np.argsort(p[2][:, 0]); o['prof'] = [[round(float(v), 8) for v in z[k]] for z in (p[2][:, 0]-s.con[0][0], hs[0], push(hs[0], L)+L.tau*slope(hh[0], L)*-wn[0], p[4])]
        s.t += dt; W = s.out(); p2 = law.pairs(W, L.s, ROOM); E1 = s.energy(p2); s.sum = getattr(s, 'sum', 0.)+E1[0]+E1[1]-E0[0]-E0[1]+dis-work; o |= dict(gmin=float(min(p[5].min() for p in p2)), over=int(s.over(W)), Eel=E1[0], Elaw=E1[1], work=work, dis=dis, bal=E1[0]+E1[1]-E0[0]-E0[1]+dis-work, sum=s.sum, ar=[float(mine._ar(b.x[b.e]).min()) for b in s.b], c=[((b.V[:, None]*b.xq).sum(0)/b.A).tolist() for b in s.b], h=[float((b.x[:b.no, 0]).max()-(b.x[:b.no, 0]).min()) for b in s.b], area=[float(abs(mine._ar(b.x[b.e], 1).sum()/2/b.A-1)) for b in s.b], nw=len(we), st=s.st)
        return o
    def over(s, W):                                # corner points of one outline inside another body or outside the room
        k = sum(int(((P < 0) | (P > np.array(ROOM))).sum()) for P in W)
        for i, P in enumerate(W):
            for j, Q in enumerate(W):
                if i != j: a, b = Q, np.roll(Q, -1, 0); c = (a[None, :, 1] > P[:, None, 1]) != (b[None, :, 1] > P[:, None, 1]); x = a[None, :, 0]+(P[:, None, 1]-a[None, :, 1])*(b-a)[None, :, 0]/np.where(b[:, 1] == a[:, 1], 1., b[:, 1]-a[:, 1])[None]; k += int(((c & (P[:, None, 0] < x)).sum(1) % 2).sum())
        return k
    def energy(s, prs): return sum(b.G/2*float(b.V@(pro(b.F)**2).sum(1)) for b in s.b), float(sum((p[4]*store(p[5], s.L)).sum() for p in prs))
    def prep_form(s, wp, we, prs, dt, fb):
        kw = dict(hb=.5*s.f, w=1., fine=4, loc=s.f, part=2., split=0); hot = int(s.o.get('hot', 0)); bs = []
        for i, b in enumerate(s.b):
            P = b.x[:b.no]; c = (b.V[:, None]*b.xq).sum(0)/b.A; k = dict(hot=(s.con[i]-c)[None], nhot=hot, rf=5.) if hot and str(i) in s.o.get('hb', '01') else {}; bs.append(Foot(Shape(P-c), Rigid(c, 0.), s.mu, **kw, **k))
        sc = FScene(bs, room=ROOM, h=s.f, pose=(), marks=MK); N = sc.N; B = np.zeros((0, N)); F = np.zeros(N); r, w = _rule(int(s.o.get('ng', 5))); v = wp[we]; x = (v[:, None, 0]+np.einsum('qk,ekd->eqd', r, np.stack([v[:, 1]-v[:, 0], v[:, 2]-v[:, 0]], 1))).reshape(-1, 2); wx = (mine._ar(v)[:, None]*w).ravel(); s.vis = []
        R = np.zeros((0, N))
        def eat(A):
            nonlocal R
            A = A.tocsr(); c = np.flatnonzero(np.diff(A.tocsc().indptr)); D = A[:, c].toarray(); D = la.qr(D, mode='r', overwrite_a=True, check_finite=False)[0][:len(c)] if len(D) > len(c) else D; E = np.zeros((len(D), N)); E[:, c] = D; R = np.r_[R, E]
            if len(R) > 3*N: R = la.qr(R, mode='r', overwrite_a=True, check_finite=False)[0][:N]
        vis = np.zeros((0, N))
        for q in np.array_split(np.arange(len(x)), len(x)//4000+1): G = sc.rows(x[q], np.zeros(len(q), int)); a = sp.diags(np.sqrt(wx[q])); eat(sp.vstack([2*a@G[3], a@(G[4]-G[2])]))
        U = []
        for i, (b, f) in enumerate(zip(s.b, fb)):
            keep = []; P0 = pro(b.F)
            for q in np.array_split(np.arange(len(b.V)), len(b.V)//4000+1):
                G = sc.rows(b.xq[q], np.full(len(q), i+1)); g = [[G[3], G[4]], [-G[2], -G[3]]]; a = sp.diags(np.sqrt(s.mu*b.V[q])); eat(sp.vstack([2*a@G[3], a@(G[4]-G[2])])); e = np.sqrt(b.V[q]*b.G*dt)
                M = lambda l, k: sp.diags(b.F[q, 0, k])@g[l][0]+sp.diags(b.F[q, 1, k])@g[l][1]; Q = [M(0, 0)-M(1, 1), M(0, 1)+M(1, 0)]; eat(sp.vstack([sp.diags(e)@z for z in Q])); V_ = b.V[q]; F += G[1].T@(V_*f[q, 0])-G[0].T@(V_*f[q, 1])
                for z, k in zip(Q, (0, 1)): F -= z.T@(V_*b.G*P0[q, k])
                keep.append(G)
            U.append([sp.vstack([k[j] for k in keep]).tocsr() for j in range(5)])
        D = law.rows_form(sc, prs, s.L.s, 1., 1); dg = np.sqrt((R**2).sum(0)); ix = np.flatnonzero(~sc.dead_ & (dg > 1e-13*dg.max())); R = la.qr(R, mode='r', check_finite=False)[0][:N]; delta = float(s.o.get('delta', 1e-12)); s.st = dict(n=len(ix), pts=len(x)+sum(len(b.V) for b in s.b)); D = [[z.tocsr() for z in p] for p in D]
        # outlines: own functions a little inside, drawn to the face
        ob = []
        for i, b in enumerate(s.b):
            P = b.x[:b.no]; t = np.roll(P, -1, 0)-np.roll(P, 1, 0); l = np.hypot(*t.T); m = np.c_[-t[:, 1], t[:, 0]]/l[:, None]*(1e-3*l)[:, None]; g = [sc.rows(P+k*m, np.full(len(P), i+1))[:2] for k in (1, 2)]; ob.append([2*g[0][j]-g[1][j] for j in (0, 1)])
        s.hr = [(sp.csr_matrix(G[1].T@p-G[0].T@q), V_) for hh, G in zip(s.hold, U) for p, q, V_ in hh]
        def solve_(rows, Fk):
            A = np.concatenate([R[:, ix]]+[(sp.diags(w)@D_)[:, ix].toarray() for w, D_ in rows]); d = 1/np.sqrt((A**2).sum(0)); n = len(ix); U_ = la.qr(np.r_[A*d, delta*np.eye(n)], mode='r', check_finite=False)[0][:n]; z = la.solve_triangular(U_, la.solve_triangular(U_, d*Fk[ix], trans='T')); c = np.zeros(N); c[ix] = d*z; return c
        def vel(c):
            o = []
            for b, G, g in zip(s.b, U, ob):
                uq = np.stack([G[1]@c, -(G[0]@c)], 1); Lq = np.stack([np.stack([G[3]@c, G[4]@c], 1), np.stack([-(G[2]@c), -(G[3]@c)], 1)], 1); uo = np.zeros_like(b.x); uo[:b.no] = np.stack([g[1]@c, -(g[0]@c)], 1); xi = b.x[b.no:]
                if len(xi): G2 = sc.rows(xi, np.full(len(xi), s.b.index(b)+1)); uo[b.no:] = np.stack([G2[1]@c, -(G2[0]@c)], 1)
                o.append((uq, Lq, uo))
            return o
        # viscous loss alone: from the rows of water and body (kept as quadratic form through a second pass)
        def visc(c):
            t = 0.
            for q in np.array_split(np.arange(len(x)), len(x)//4000+1): G = sc.rows(x[q], np.zeros(len(q), int)); t += float(wx[q]@(4*(G[3]@c)**2+((G[4]-G[2])@c)**2))
            return t+sum(float(b.V@(4*(G[3]@c)**2+((G[4]-G[2])@c)**2))*s.mu for b, G in zip(s.b, U))
        s.visc = visc; return D, None, F, vel, solve_
    def prep_ref(s, wp, we, nb, prs, dt, fb):
        # one mesh: water + bodies glued at the outline nodes
        P = [wp]; E = [we]; lab = [np.zeros(len(we), int)]; n = len(wp); o = nb; fe = len(we); st = []
        for i, b in enumerate(s.b):
            m = np.r_[np.arange(o, o+b.no), n+np.arange(len(b.x)-b.no)]; o += b.no; P.append(b.x[b.no:]); n += len(b.x)-b.no; E.append(m[b.e]); lab.append(np.full(len(b.e), i+1)); st.append((fe, m)); fe += len(b.e)
        R = Ref((np.concatenate(P), np.concatenate(E), np.concatenate(lab)), [s.mu]*len(s.b), [], int(s.o.get('k', 2)), go=False); N = R.N; F = np.zeros(2*N); K = R.K; U = []
        for b, f, (e0, m) in zip(s.b, fb, st):
            v, gx, gy = R.grad(b.xq, e0+b.eq); P0 = pro(b.F); e = np.sqrt(b.V*b.G*dt); A = sp.diags(b.F[:, 0, 0])@gx+sp.diags(b.F[:, 1, 0])@gy; B = sp.diags(b.F[:, 0, 1])@gx+sp.diags(b.F[:, 1, 1])@gy; Q = [sp.hstack([A, -B]).tocsr(), sp.hstack([B, A]).tocsr()]
            for z, k in zip(Q, (0, 1)): y = sp.diags(e)@z; K = K+y.T@y; F -= z.T@(b.V*b.G*P0[:, k])
            for l in (0, 1): F[l*N:(l+1)*N] += v.T@(b.V*f[:, l])
            U.append((v, gx, gy, m))
        D = []
        s.hr = [(sp.hstack([sp.csr_matrix(p@v), sp.csr_matrix(q@v)]).tocsr(), V_) for hh, (v, _, _, _) in zip(s.hold, U) for p, q, V_ in hh]
        for i, j, y, z, w, h, n_, _a, _b in prs:
            d = -R.phi(y, i); d = d+R.phi(z, j) if j >= 0 else d; D.append([sp.hstack([sp.diags(q[:, 0])@d, sp.diags(q[:, 1])@d]).tocsr() for q in (n_, np.c_[n_[:, 1], -n_[:, 0]])])
        s.st = dict(n=int(2*N), pts=0, off=float(R.off))
        def solve_(rows, Fk):
            sp_, dn_ = [r for r in rows if len(r[0]) > 1], [r for r in rows if len(r[0]) == 1]; Kk = K+sum((lambda A: A.T@A)(sp.diags(w)@D_) for w, D_ in sp_)       # the holder's full rows: by the small system (Woodbury)
            H = np.array([w[0]*np.asarray(h_.todense()).ravel() for w, h_ in dn_]); R.go(Kk.tocsr(), np.c_[Fk, H.T]); s.st['last'] = float(R.last); Z = R.u[:, 1:]; return R.u[:, 0]-Z@np.linalg.solve(np.eye(len(H))+H@Z, H@R.u[:, 0])
        def vel(u):
            o = []
            for v, gx, gy, m in U: a, b = u[:N], u[N:]; o.append((np.stack([v@a, v@b], 1), np.stack([np.stack([gx@a, gy@a], 1), np.stack([gx@b, gy@b], 1)], 1), np.stack([a[m], b[m]], 1)))
            return o
        s.visc = lambda u: float(u@(R.K@u)); return D, None, F, vel, solve_
def _rule(n): from core import trirule; return trirule(n)
def sched(o):                                      # push N(t), slide X(t); times of the parts
    N1, N2, X = float(o.get('N', 10)), float(o.get('N2', 1)), float(o.get('X', .01)); T = [float(z) for z in o.get('T', '300/600/900/930').split('/')]
    return lambda t: (N1, 0.) if t <= T[0]*(1+1e-9) else (N2, 0.) if t <= T[1]*(1+1e-9) else (N1, 0.) if t <= T[2]*(1+1e-9) else (N1, X)
def steps(o):                                      # step lengths: grow by a fixed factor from each event on; half=1 cuts every one in two
    T = [float(z) for z in o.get('T', '300/600/900/930').split('/')]; d0 = [float(z) for z in o.get('d0', '.2/.2/.2/.2').split('/')]; gr = float(o.get('gr', 1.6)); mx = [float(z) for z in o.get('dm', '60/60/60/2').split('/')]; h = 2**int(o.get('half', 0)); t0 = 0.; r = []
    for T1, d, m in zip(T, d0, mx):
        z = []
        while sum(z) < T1-t0-1e-9: z.append(d); d = min(m, d*gr)
        z = np.array(z)*(T1-t0)/sum(z); r += [v/h for v in z for _ in range(h)]; t0 = T1
    return r
if __name__ == '__main__':
    o = dict(z.split('=') for z in sys.argv[2:]); so = dict(o); o['_sched'] = sched(o); o['_ev'] = [float(z) for z in o.get('T', '300/600/900/930').split('/')]; m = March(o); out = open(sys.argv[1], 'a'); out.write(json.dumps(dict(set=so))+'\n'); t0 = time.time(); S = steps(o); print('steps', len(S), 'body triangles', [len(b.e) for b in m.b], 'outline', [b.no for b in m.b], flush=True); n = int(o.get('nmax', 10**6))
    for k, dt in enumerate(S[:n]):
        try: d = m.step(dt)
        except Exception as e:
            import traceback; traceback.print_exc(); out.write(json.dumps(dict(fail=repr(e)[:200], k=k))+'\n'); break
        d['sec'] = time.time()-t0; out.write(json.dumps(d, default=float)+'\n'); out.flush(); print('step %d t %.3f dt %.3f gap %.5f over %d law %.3f vn %.3e vt %.3e hold %s y %s Eel %.4f Elaw %.4f bal %.1e sum %.1e it %d conv %.0e area %.0e nw %d %s %.0fs' % (k, d['t'], dt, d['gmin'], d['over'], d['law']+d['lawd'], d['vn'], d['vt'], ' '.join('%.3f' % z for z in d['hold']), ' '.join('%.5f,%.5f' % tuple(c) for c in d['c']), d['Eel'], d['Elaw'], d['bal'], d['sum'], d['it'], d['conv'], max(d['area']), d['nw'], d['st'], d['sec']), flush=True)
        if d['over'] or min(d['ar']) <= 0: print('step STOP', flush=True); break
