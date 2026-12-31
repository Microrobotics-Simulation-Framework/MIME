"""march.py: a told disc (or several) in motion with skin.py's variant C. One step: carry the old flow with the moving grids (two inner times, skew, unsymmetric), then the friction solve (symmetric).
Beside the plain step: the two-step rule on the same matrices. python march.py scene=disc-glide,dt=.05,rho=100,H=.25,..."""
import sys, json, time, math, resource, os, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
import skin
from skin import Flow, ROOM, PI
import scene10 as sc, pypardiso
def mul(a, b):                                     # as skin.mul; places 6, 7, 8 = change in time of value and slopes at a fixed place
    o = np.empty(np.broadcast_shapes(a.shape, b.shape)); A, B = np.moveaxis(a, -1, 0), np.moveaxis(b, -1, 0); a0, ax, ay, axx, axy, ayy = A[:6]; b0, bx, by, bxx, bxy, byy = B[:6]
    o[..., 0] = a0*b0; o[..., 1] = ax*b0+a0*bx; o[..., 2] = ay*b0+a0*by; o[..., 3] = axx*b0+2*ax*bx+a0*bxx; o[..., 4] = axy*b0+ax*by+ay*bx+a0*bxy; o[..., 5] = ayy*b0+2*ay*by+a0*byy
    if len(A) == 9: at, atx, aty = A[6:]; bt, btx, bty = B[6:]; o[..., 6] = at*b0+a0*bt; o[..., 7] = atx*b0+at*bx+ax*bt+a0*btx; o[..., 8] = aty*b0+at*by+ay*bt+a0*bty
    return o
def comp(a, f, f1, f2):
    o = np.empty(a.shape); ax, ay = a[..., 1], a[..., 2]; o[..., 0] = f; o[..., 1] = f1*ax; o[..., 2] = f1*ay; o[..., 3] = f2*ax*ax+f1*a[..., 3]; o[..., 4] = f2*ax*ay+f1*a[..., 4]; o[..., 5] = f2*ay*ay+f1*a[..., 5]
    if a.shape[-1] == 9: o[..., 6] = f1*a[..., 6]; o[..., 7] = f2*ax*a[..., 6]+f1*a[..., 7]; o[..., 8] = f2*ay*a[..., 6]+f1*a[..., 8]
    return o
skin.mul, skin.comp = mul, comp
from skin import inv, h3, one_minus
def ride(J, V): return np.concatenate([J, -(V[0]*J[..., 1:2]+V[1]*J[..., 2:3]), -(V[0]*J[..., 3:4]+V[1]*J[..., 4:5]), -(V[0]*J[..., 4:5]+V[1]*J[..., 5:6])], -1)      # moves with speed V
def rest(J): return np.concatenate([J, np.zeros(J.shape[:-1]+(3,))], -1)
class March(Flow):
    ready = False
    def shape0(s, kind, gap, N, turn): s.c = s.c0.copy(); s.Rm = s.R
    def __init__(s, scene, dt, rho, plant='', **k):
        s.d = sc.load(scene); s.pose, s.rate = sc.pose(s.d), sc.rate(s.d); s.c0 = np.array(s.pose(0.))[:, :2]; assert all(abs(b['R']-skin.R) < 1e-12 for b in s.d['bodies']); s.dens, s.dt, s.plant = rho, dt, plant; k.setdefault('var', 'C'); k.setdefault('eps', 1e-5); super().__init__('wall' if len(s.c0) == 1 else 'duo', .1, a=rho, **k)
        s.dc = np.zeros_like(s.c0); n4 = 4*s.K; s.off = np.cumsum([0, s.room.n]+[g.n for g in s.G]); s.nq = s.off[-1]; s.nt = s.nq+n4; V = s.room.V; on = lambda V: (V[:, 0] < 1e-9) | (V[:, 1] < 1e-9) | (V[:, 0] > ROOM[0]-1e-9) | (V[:, 1] > ROOM[1]-1e-9); keep = np.ones(s.nt, bool); keep[:s.room.n] = ~np.r_[np.repeat(on(V), 3), on(V[s.room.E].mean(1))]; s.told = np.concatenate([s.nq+4*k+np.arange(1, 4) for k in range(s.K)]); keep[s.told] = False; s.fr = np.flatnonzero(keep); s.weaklaw()
    def build(s): pass
    def go(s, t):                                  # everything at time t
        c = np.array(s.pose(t))[:, :2]; s.V = np.array(s.rate(t))
        for k, g in enumerate(s.G): e = c[k]-s.c[k]; g.V = g.V+e; g.a = g.a+e; s.rim[k] = s.rim[k]+e
        s.c = c; s.pieces(); s.boxes()
    def fun(s, x, tg):                             # as rows() for variant C, with the change in time
        K = s.K; on = [k for k in range(K) if tg[1+k] is not None]; D = [ride(s.Dj(x, k)[..., 0, :], s.V[k]) for k in range(K)]+[rest(s.Dj(x, K)[..., 0, :])]; f, N = {}, {}
        for k in on: N[k] = ride(s.G[k].jets(tg[1+k], x), s.V[k]); f[k] = np.einsum('mpda,md->mpa', N[k], s.f[k][s.G[k].dof[tg[1+k]//3]])
        y = x[..., 1]; t = np.clip((y-(s.L0-s.B0))/s.B0, 0, 1); z = np.zeros(x.shape[:-1]+(6,)); z[..., 0] = 1-t*t*(3-2*t); z[..., 2] = -6*t*(1-t)/s.B0; z[..., 5] = np.where((t > 0) & (t < 1), -(6-12*t)/s.B0**2, 0); f[K] = rest(z); w, g = {}, {}
        for b in on:
            w[b] = f[b]; q = f[b]
            for c in on+[K]:
                if c == b: continue
                t = mul(D[b], inv(D[b]+D[c])); w[b] = mul(w[b], one_minus(mul(f[c], h3(t)))); q = mul(q, one_minus(mul(f[c], one_minus(mul(one_minus(t), one_minus(t))))))
            if s.var == 'D':
                q = w[b]
                for c in range(K+1):
                    if c != b: t = 2*mul(D[b], inv(D[b]+D[c])); t[..., 0] += 1; q = mul(q, inv(t))
            g[b] = mul(q, mul(mul(D[b], D[b]), sum(inv(D[b]+D[c]) for c in range(K+1) if c != b)))
        w0 = one_minus(sum(w.values())); o = [mul(w0[..., None, :], rest(s.room.jets(tg[0], x)))]+[mul(g[b][..., None, :], N[b]) for b in on]+[mul(w[b][..., None, :], ride(s.rigid(x, b), s.V[b])) for b in on]; return np.concatenate(o, 2), on
    def three(s, J, w, d, c):                      # friction, mass, carrying of a batch
        r = np.sqrt(w)[..., None]; B = np.concatenate([(J[..., 3]-J[..., 5])*r, 2*J[..., 4]*r], 1); C1, C2 = J[..., 1]*r, J[..., 2]*r; q = lambda a, b: np.einsum('mpi,mpj->mij', a, b, optimize=True); C = np.concatenate([C1, C2], 1); out = [q(B, B), s.dens*q(C, C)]
        if c is not None:
            z = c[d]; cx = np.einsum('mpi,mi->mp', J[..., 2], z)[..., None]; cy = -np.einsum('mpi,mi->mp', J[..., 1], z)[..., None]; mv = J.shape[-1] == 9 and s.plant != 'still'; Y = [J[..., 7]*mv if J.shape[-1] == 9 else 0, J[..., 8]*mv if J.shape[-1] == 9 else 0]; A1 = Y[0]+cx*J[..., 3]+cy*J[..., 4]; A2 = Y[1]+cx*J[..., 4]+cy*J[..., 5]; out.append(s.dens*(q(C1, A1*r)+q(C2, A2*r)))
        return out
    def mats(s, t, c=None):
        tq0 = time.time(); s.go(t); I, Jx, V = [], [], [[], [], []]; g1, w1 = np.polynomial.legendre.leggauss(s.ng); g1, w1 = (g1+1)/2, w1/2; u, v = [z.ravel() for z in np.meshgrid(g1, g1, indexing='ij')]; ww = np.outer(w1, w1).ravel()
        tot, cnt = [0, 0, 0], [0]
        def flush():
            if not I: return
            i, j = np.concatenate(I), np.concatenate(Jx)
            for q in range(3):
                if V[q]: tot[q] = tot[q]+sp.csr_matrix((np.concatenate(V[q]), (i, j)), (s.nt, s.nt)); V[q].clear()
            I.clear(); Jx.clear(); cnt[0] = 0
        def put(d, M):
            n = d.shape[1]; I.append(np.repeat(d, n, 1).ravel()); Jx.append(np.tile(d, (1, n)).ravel()); [V[i].append(m.ravel()) for i, m in enumerate(M)]; cnt[0] += I[-1].size
            if cnt[0] > 1.5e7: flush()
        t4, q4 = np.polynomial.legendre.leggauss(5); t4, q4 = (t4+1)/2, q4/2; a, b = [z.ravel() for z in np.meshgrid(t4, t4, indexing='ij')]; wt = np.outer(q4*t4, q4).ravel(); X, Wt, Tg = [], [], []
        for P, tq in zip(s.far, s.tf):
            P = np.array(P); n = len(P)-2; e, f = P[1:-1]-P[0], P[2:]-P[0]; X.append(P[0]+a[None, :, None]*(e[:, None]+b[None, :, None]*(f-e)[:, None])); Wt.append((e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0])[:, None]*wt); Tg += [tq]*n
        X, Wt, Tg = np.concatenate(X), np.concatenate(Wt), np.array(Tg); s.area = Wt.sum()
        for i in range(0, len(X), 3000): z = slice(i, i+3000); d = s.room.dof[Tg[z]//3]; put(d, s.three(s.room.jets(Tg[z], X[z]), Wt[z], d, c))
        tg = s.tn[s.iw]; code = (tg[:, 1] >= 0)*1+(tg[:, 2] >= 0)*2
        for cd in (1, 2, 3):
            ix = np.flatnonzero(code == cd)
            for i in range(0, len(ix), 1200):
                j = ix[i:i+1200]; x, m, _, _ = s.place(s.W[s.iw[j]], s.B[j], u, v); m = np.maximum(m*ww, 0); T = [tg[j, 0]]+[tg[j, 1+k] if cd >> k & 1 else None for k in range(s.K)]; J, on = s.fun(x, T); s.area += m.sum(); d = np.concatenate([s.room.dof[T[0]//3]]+[s.off[1+k]+s.G[k].dof[T[1+k]//3] for k in on]+[np.tile(s.nq+4*k+np.arange(4), (len(j), 1)) for k in on], 1); put(d, s.three(J, m, d, c))
        flush(); s.tim[0] += time.time()-tq0; return [z if sp.issparse(z) else None for z in tot]
    def weaklaw(s):
        o = [[], [], [], []]; t4, q4 = np.polynomial.legendre.leggauss(5); t4, q4 = (t4+1)/2, q4/2; a, b = [z.ravel() for z in np.meshgrid(t4, t4, indexing='ij')]; wt = np.outer(q4*t4, q4).ravel(); p = s.room.parts(); X = p[:, :1]+a[None, :, None]*(p[:, 1:2]-p[:, :1]+b[None, :, None]*(p[:, 2:3]-p[:, 1:2])); e, f = p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]; W = (e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0])[:, None]*wt; q = np.arange(len(p))
        def put(d, M): n = d.shape[1]; o[0].append(np.repeat(d, n, 1).ravel()); o[1].append(np.tile(d, (1, n)).ravel()); o[2].append(M[0].ravel()); o[3].append(M[1].ravel())
        d = s.room.dof[q//3]; put(d, s.three(s.room.jets(q, X), W, d, None)); g1, w1 = np.polynomial.legendre.leggauss(s.ng); g1, w1 = (g1+1)/2, w1/2; u, v = [z.ravel() for z in np.meshgrid(g1, g1, indexing='ij')]; ww = np.outer(w1, w1).ravel()
        for k in range(s.K):
            W, m = [], []
            for i, P in enumerate(s.G[k].parts()): l = []; s.wedges([tuple(z) for z in P], k, W, l); m += [i]*len(l)
            W, m = np.array(W), np.array(m); x, me, _, _ = s.place(W, np.tile([0., 1, 0, 1], (len(W), 1)), u, v); D = s.Dj(x, k)[..., 0, :]; d = s.off[1+k]+s.G[k].dof[m//3]; put(d, s.three(mul((mul(D, D)/.25)[..., None, :], s.G[k].jets(m, x)), np.maximum(me*ww, 0), d, None))
        I, J = np.concatenate(o[0]), np.concatenate(o[1]); s.Kw, s.Mw = [s.o['eps']*sp.csr_matrix((np.concatenate(z), (I, J)), (s.nt, s.nt)) for z in o[2:]]
    tim = [0., 0.]
    def z(s, t): return np.array(s.rate(t))[:, :3].ravel()
    def carry(s, X, z0, z1):                       # X: old flows (columns) -> flows after the carrying, leftover impulse on the told rows
        tq0 = time.time(); fr, to, dt = s.fr, s.told, s.dt; M0, M1, Mq, Sq = s.M0, s.M1, s.Mq, s.Sq; sg = (.5-1/12**.5, .5+1/12**.5); Mb = (Mq[0]+Mq[1])/2; c = lambda f: dt/2*sum(f(q)*S for q, S in zip(sg, Sq))
        A = [[M0/2+c(lambda q: (1-q)**2), Mb/2+c(lambda q: q*(1-q))], [-Mb/2+c(lambda q: q*(1-q)), M1/2+c(lambda q: q*q)]]; n = len(fr)
        if s.lu1 is None: B = sp.bmat([[Q.tocsr()[fr][:, fr] for Q in r] for r in A]).tocsc(); s.d1 = 1/np.sqrt(np.r_[M0.diagonal()[fr], M1.diagonal()[fr]]); s.B1 = sp.diags(s.d1)@B@sp.diags(s.d1); s.B1 = s.B1.tocsr(); s.B1.sort_indices(); s.lu1 = pypardiso.PyPardisoSolver(mtype=11)
        a, b = np.zeros_like(X), np.zeros_like(X); a[to] = z0[:, None]; b[to] = z1[:, None]; R0 = M0@X; r = s.d1[:, None]*np.r_[(R0-A[0][0]@a-A[0][1]@b)[fr], (-(A[1][0]@a)-A[1][1]@b)[fr]]; q = s.lu1.solve(s.B1, r)
        for _ in range(2): q = q+s.lu1.solve(s.B1, r-s.B1@q)
        s.r1 = float(abs(r-s.B1@q).max()/max(abs(r).max(), 1e-300)); q = s.d1[:, None]*q; a[fr] = q[:n]; b[fr] = q[n:]; s.lu1.free_memory(everything=True); lA, lB = (A[0][0]@a+A[0][1]@b-R0)[to], (A[1][0]@a+A[1][1]@b)[to]; left = lA+lB; s.w1 = float(z0@lA[:, 0]+z1@lB[:, 0]); s.tim[1] += time.time()-tq0; s.loss1 = np.einsum('ij,ij->j', a-X, M0@(a-X))/2; return b, left
    def visc(s, f, r):                             # (M1 + f dt K1) x = M1 r, told rows held
        A = (s.M1+f*s.dt*s.K1).tocsr(); fr, to = s.fr, s.told; d = 1/np.sqrt(A.diagonal()[fr]); S = (sp.diags(d)@A[fr][:, fr]@sp.diags(d)).tocsc(); x = np.zeros(s.nt); x[to] = s.z1; b = s.M1@r; q = d*(b-A@x)[fr]; lu = sl.splu(S, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); y = lu.solve(q)
        for _ in range(2): y = y+lu.solve(q-S@y)
        s.S, s.lu = S, lu; x[fr] = d*y; return x, (A@x-b)[to]
    def run(s, T):
        n = int(round(T/s.dt)); x = np.zeros(s.nt); x[s.told] = s.z(0.); old = x.copy(); y2 = x.copy(); w2 = None; pl = np.zeros(len(s.told)); out = []; K, M, _ = s.mats(0.); s.M0 = M+s.Mw; E0 = x@(M@x)/2; Mord = M; sg = (.5-1/12**.5, .5+1/12**.5); cy = y2.copy(); EO2 = 0.
        for i in range(n):
            t0, t1 = i*s.dt, (i+1)*s.dt; tt = time.time(); s.Mq, s.Sq = [], []
            res = []
            for run in (0, 1):                     # plain and two-step flows carry themselves: each with its own flow
                X = x[:, None] if run == 0 else np.stack([y2, w2], 1) if w2 is not None else y2[:, None]; cur, bef = (x, old) if run == 0 else (y2, cy)
                if run == 1 and i == 0: res.append(None); continue
                s.Mq, s.Sq = [], []
                for q in sg: _, Mm, N = s.mats(t0+q*s.dt, cur+q*(cur-bef) if i else cur); s.Mq.append(Mm+s.Mw); s.Sq.append((N-N.T)/2)
                if run == 0: K1, M1, _ = s.mats(t1); s.aerr = s.area-(48-s.K*PI*s.R**2); s.K1, s.M1 = K1+s.Kw, M1+s.Mw
                s.lu1 = None; s.z1 = s.z(t1); b, left = s.carry(X, s.z(t0), s.z1); res.append((b, left, s.loss1[0], s.r1, s.w1))
                if not two_on: break
            b, left, l1, r1, w1 = res[0]; E_old = x@(s.M0@x)/2; xn, r2 = s.visc(1., b[:, 0]); F = (left[:, 0]+r2)/s.dt; E1 = xn@(s.M1@xn)/2; spent = s.dt*(xn@(s.K1@xn)); jump = (xn-b[:, 0])@(s.M1@(xn-b[:, 0]))/2; work = F@s.z1*s.dt; rec = dict(t=t1, F=F.tolist(), E=xn@(M1@xn)/2, weak=float(E1-xn@(M1@xn)/2), book1=float(b[:, 0]@(s.M1@b[:, 0])/2-E_old+l1-w1), book2=float(E1-b[:, 0]@(s.M1@b[:, 0])/2+spent+jump-r2@s.z1), turn=float(abs(work)+spent), r1=r1, area=s.aerr); old, x = x, xn
            if not np.isfinite(F).all(): raise SystemExit('STOP: not finite')
            if two_on:
                if i == 0: y2n, w2, F2, pl = xn.copy(), b[:, 0].copy(), F, left[:, 0]
                elif i == 1: b2, l2 = res[1][:2]; y2n, r = s.visc(1., b2[:, 0]); F2 = (l2[:, 0]+r)/s.dt; w2, pl = b2[:, 0].copy(), l2[:, 0]
                else: b2, l2 = res[1][:2]; y2n, r = s.visc(2/3, (4*b2[:, 0]-b2[:, 1])/3); F2 = (1.5*r+2*l2[:, 0]-.5*(l2[:, 1]+pl))/s.dt; w2, pl = b2[:, 0].copy(), l2[:, 0]
                cy, y2 = y2, y2n; rec['F2'] = F2.tolist(); rec['E2'] = float(y2@(M1@y2)/2)
            s.M0 = s.M1; rec['part'] = [round(z, 1) for z in s.tim]; s.tim = [0., 0.]; rec['sec'] = round(time.time()-tt, 1); out.append(rec); print(json.dumps(rec), flush=True)
        n_ = s.S.shape[0]; hi = sl.eigsh(s.S, 1, return_eigenvectors=False, tol=1e-2)[0]; lo = sl.eigsh(s.S, 1, sigma=0, OPinv=sl.LinearOperator((n_, n_), s.lu.solve), return_eigenvectors=False, tol=1e-2)[0]; print(json.dumps(dict(done=1, cond=float('%.3g' % (hi/lo)), unknowns=len(s.fr), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2), o=s.o)), flush=True); return out
two_on = True
if __name__ == '__main__':
    k = {}
    for z in sys.argv[1].split(','): a, b = z.split('='); k[a] = b if a in ('scene', 'plant', 'var') else int(b) if a in ('N', 'ng') else float(b)
    two_on = bool(k.pop('two', 1)); T = k.pop('T', 1.); print(json.dumps(dict(run=k)), flush=True); March(**k).run(T)
