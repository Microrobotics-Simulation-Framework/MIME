"""Ball (radius 1) moving along the axis of a round tank or a round room, full flow equations (viscosity 1, fluid density rho), nothing depends on the angle about the axis.
Fitted mesh that moves with the ball, squares with quadratic speed and linear pressure, second order in time, speeds at the ball and force from the weak form.
python axi.py OUT.npz key=value ...
room=tank R H | room=ball R (centre 0) ; z0 start of the centre (tank: over the floor); rho; carry=1|0 (0: the flow does not carry itself, only the old flow seen from the moving ball)
told: path=sudden|soft U (speed along +z; soft: speed rises like sin^2 over T0) ; free: path=free mb (ball density / fluid density) W (outside force along z)
n (angle cells), m (radial cells), dt, T, gap (stop), out (time between kept values)"""
import sys, time, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
a = dict(room='tank', R='6', H='20', z0='10', rho='1', carry='1', path='sudden', U='1', T0='.4', mb='2', W='1', n='32', m='20', dt='.02', T='1', gap='.02', out='.05', d0='.15', first='1e-4', grow='1.15', stop='0', full='', init='')
for q in sys.argv[2:]: k, v = q.split('='); assert k in a, k; a[k] = v
f = lambda k: float(a[k]); R, H, rho, U0, T0, mb, W, dtm, T, d0 = [f(k) for k in 'R H rho U T0 mb W dt T d0'.split()]; n, m = int(a['n']), int(a['m']); tank, free, carry = a['room'] == 'tank', a['path'] == 'free', f('carry')
Mb = 4/3*np.pi*mb*rho
if tank: n1 = n//4; n3 = n//4; n2 = n-n1-n3
G1 = np.arange(2*n+1)/(2*n); B1 = np.arange(2*m+1)/(2*m); ns = 2*n+1; N = ns*(2*m+1)     # node = layer*ns + angle; angle 0 = below
def nodes(z):
    if tank:
        t1 = np.arctan2(R, z); t2 = np.pi-np.arctan2(R, H-z); th = np.interp(np.arange(ns), [0, 2*n1, 2*(n1+n2), 2*n], [0, t1, t2, np.pi]); s, c = np.sin(th), -np.cos(th); L = np.full(ns, np.inf)
        with np.errstate(divide='ignore'): L = np.minimum(np.where(s > 1e-12, R/np.maximum(s, 1e-12), np.inf), np.where(c < 0, z/np.maximum(-c, 1e-300), (H-z)/np.maximum(c, 1e-300)))
    else: th = np.pi*G1; s, c = np.sin(th), -np.cos(th); L = -z*c+np.sqrt(R*R-z*z*s*s)
    D = L-1; be = np.log1p(D/d0); r = 1+D*np.expm1(be*B1[:, None])/np.expm1(be); s[[0, -1]] = 0; return np.stack([(r*s).ravel(), (z+r*c).ravel()], 1)
E = np.array([[(2*j+q)*ns+2*i+p for q in range(3) for p in range(3)] for j in range(m) for i in range(n)]); Q = np.array([[(j+q)*(n+1)+i+p for q in range(2) for p in range(2)] for j in range(m) for i in range(n)]); NP = (n+1)*(m+1)
x, w = np.polynomial.legendre.leggauss(4); x = (x+1)/2; w = w/2; S = lambda x: np.stack([2*(x-.5)*(x-1), 4*x*(1-x), 2*x*(x-.5)], -1); dS = lambda x: np.stack([4*x-3, 4-8*x, 4*x-1], -1); X, Y = [q.ravel() for q in np.meshgrid(x, x)]; wq = np.outer(w, w).ravel()
ph = np.einsum('qj,qi->qji', S(Y), S(X)).reshape(16, 9); dp = np.stack([np.einsum('qj,qi->qji', S(Y), dS(X)).reshape(16, 9), np.einsum('qj,qi->qji', dS(Y), S(X)).reshape(16, 9)], 1); l = lambda x: np.stack([1-x, x], -1); ps = np.einsum('qj,qi->qji', l(Y), l(X)).reshape(16, 4)
ir = E; iz = E+N; ip = Q+2*N; dof = np.concatenate([ir, iz, ip], 1); I = np.repeat(dof, 22, 1).ravel(); J = np.tile(dof, (1, 22)).ravel(); ND = 2*N+NP
ball = np.arange(ns); wall = np.arange(N-ns, N); axis = np.r_[np.arange(0, N, ns), np.arange(ns-1, N, ns)]
fix = np.unique(np.r_[ball, wall, axis, wall+N, [2*N+NP-1]]); bz = ball+N; isf = np.zeros(ND, bool); isf[fix] = True; isf[bz] = True; fr = np.where(~isf)[0]
Tr = sp.csr_matrix((np.ones(len(fr)+ns), (np.r_[fr, bz], np.r_[np.arange(len(fr)), np.full(ns, len(fr))])), shape=(ND, len(fr)+1))       # last unknown: the ball's speed
def system(P, c0, h, adv):
    """matrix and load for: rho (c0 u + h + adv.grad u) = -grad p + div 2D(u); h, adv at nodes"""
    Xe = P[E]; Jc = np.einsum('qkj,ejx->eqkx', dp, Xe); det = Jc[..., 0, 0]*Jc[..., 1, 1]-Jc[..., 0, 1]*Jc[..., 1, 0]; assert det.max() < 0, 'mesh folded'
    g = np.stack([(Jc[..., 1, 1, None]*dp[None, :, 0]-Jc[..., 0, 1, None]*dp[None, :, 1]), (-Jc[..., 1, 0, None]*dp[None, :, 0]+Jc[..., 0, 0, None]*dp[None, :, 1])], 2)/det[..., None, None]; rr = np.einsum('qj,ej->eq', ph, Xe[..., 0]); W_ = -2*np.pi*det*wq*rr
    ad = np.einsum('qj,ejx->eqx', ph, adv[E]); cg = np.einsum('eqx,eqxj->eqj', ad, g); M = np.einsum('eq,qi,qj->eij', W_, ph, ph); C = np.einsum('eq,qi,eqj->eij', W_, ph, cg); g0, g1 = g[:, :, 0], g[:, :, 1]; k = lambda A, B_: np.einsum('eq,eqi,eqj->eij', W_, A, B_, optimize=True); pr = np.broadcast_to(ph, g0.shape)/rr[..., None]
    A = np.zeros((len(E), 22, 22)); K0, K1 = k(g0, g0), k(g1, g1); MC = rho*(c0*M+C); A[:, :9, :9] = MC+2*K0+K1+2*k(pr, pr); A[:, 9:18, 9:18] = MC+2*K1+K0; A[:, :9, 9:18] = k(g1, g0); A[:, 9:18, :9] = k(g0, g1)
    pq = np.broadcast_to(ps, (len(E), 16, 4)); B0 = -k(g0+pr, pq); B1_ = -k(g1, pq); A[:, :9, 18:] = B0; A[:, 9:18, 18:] = B1_; A[:, 18:, :9] = B0.transpose(0, 2, 1); A[:, 18:, 9:18] = B1_.transpose(0, 2, 1)
    b = np.zeros(ND); fe = -rho*np.einsum('eij,ejx->eix', M, h[E]); np.add.at(b, ir, fe[..., 0]); np.add.at(b, iz, fe[..., 1]); return sp.csr_matrix((A.ravel(), (I, J)), shape=(ND, ND)), b, (M, K0, K1)
def told(t):
    if a['path'] == 'sudden' or t >= T0: return U0*(t-(0 if a['path'] == 'sudden' else T0/2)), U0
    return U0*(t/2-T0/(4*np.pi)*np.sin(2*np.pi*t/T0)), U0*np.sin(np.pi*t/T0/2)**2 if False else U0*(1-np.cos(2*np.pi*t/T0))/2
if a['path'] == 'soft':                                                                       # s' = U sin^2(pi t / (2 T0)) up to T0, then U
    told = lambda t: (U0*(t/2-T0/(2*np.pi)*np.sin(np.pi*t/T0)), U0*np.sin(np.pi*t/T0/2)**2) if t < T0 else (U0*(t-T0/2), U0)
if f('stop'): told0 = told; told = lambda t: told0(t) if t <= f('stop')+1e-9 else (told0(f('stop'))[0], 0.)
z = f('z0'); P = nodes(z); u = np.zeros((N, 2)); hist = [(P, u, z, 0.)]; t = 0.; dt = f('first'); dto = None; out = []; tick = f('out'); Jm = 0.; Jh = [0., 0.]; Fo = None; c = time.time(); k = 0
if a['init']:                                                                                  # start from a given flow on the nodes (told motion only), made volume-keeping once without a force
    zi = np.load(a['init']); t = float(zi['t']); z = f('z0')+told(t)[0]; V = told(t)[1]; P = nodes(z); u = zi['u'].astype(float); cc = 1e7; A, b, el = system(P, cc, -cc*u, 0*u); Ar = (Tr.T@A@Tr).tocsc(); br = Tr.T@b; y = sl.splu(Ar[:-1, :-1].tocsc()).solve(br[:-1]-Ar[:-1, -1].toarray().ravel()*V); so = Tr@np.r_[y, V]
    un = np.stack([so[:N], so[N:2*N]], 1); print('start from', a['init'], 't', t, 'largest change', abs(un-u).max(), flush=True); hist = [(P, un, z, V)]
while t < T-1e-12:
    nx = (np.floor(t/tick+1e-9)+1)*tick; d = min(dt, dtm); rem = nx-t; d = rem/np.ceil(rem/d-1e-9)
    if dto and d > 2*dto: d = rem/np.ceil(rem/(2*dto))
    P1, u1, z1, V1 = hist[-1]; tn = t+d
    if dto is None: c0, c1, c2 = 1/d, -1/d, 0.; P2, u2, z2, V2 = hist[-1]; e = 0.
    else: q = d/dto; c0 = (1+2*q)/(1+q)/d; c1 = -(1+q)/d; c2 = q*q/(1+q)/d; P2, u2, z2, V2 = hist[-2]; e = q
    Vs = V1+e*(V1-V2); zn = (Vs-c1*z1-c2*z2)/c0 if free else f('z0')+told(tn)[0]; Pn = nodes(zn); wm = c0*Pn+c1*P1+c2*P2; us = u1+e*(u1-u2); us[ball, 1] = Vs if free else told(tn)[1]
    A, b, el = system(Pn, c0, c1*u1+c2*u2, carry*us-wm); Ar = (Tr.T@A@Tr).tocsc(); br = Tr.T@b
    if free: Ar = Ar+sp.csc_matrix(([Mb*c0], ([len(fr)], [len(fr)])), shape=Ar.shape); br[-1] += W-Mb*(c1*V1+c2*V2); sol = Tr@sl.splu(Ar, permc_spec='COLAMD').solve(br); V = sol[bz[0]]
    else: V = told(tn)[1]; g_ = Ar[:-1, :-1]; y = sl.splu(g_.tocsc()).solve(br[:-1]-Ar[:-1, -1].toarray().ravel()*V); sol = Tr@np.r_[y, V]
    F = float((A@sol-b)[bz].sum()); Jh = [Jh[-1], (F-c1*Jh[-1]-c2*Jh[-2])/c0]; Jm = Jh[-1]; un = np.stack([sol[:N], sol[N:2*N]], 1); ue = un[E]; K = rho/2*np.einsum('eix,eij,ejx->', ue, el[0], ue)
    z = zn; hist = [hist[-1], (Pn, un, zn, V)]; Fo = F; t = tn; dto = d; dt = d*f('grow') if dt < dtm else dt; dt = max(dt, d) ; k += 1
    if free: gp = z-1 if tank else 0
    if abs(t-round(t/tick)*tick) < 1e-9 or k < 3: out.append((t, z, V, F, Jm, K))
    if a['full'] and min(abs(t-float(q)) for q in a['full'].split(',')) < 1e-7:              # the whole flow on the mesh's nodes
        np.savez(sys.argv[1].replace('.npz', '_full%05d.npz' % round(1e5*t+1e-6)), u=un, z=z, V=V, t=t, F=F, n=n, m=m, R=R, d0=d0)
    if f('stop') and abs(t-f('stop')) < 1e-9: dto = None; dt = f('first')
    if tank and (z-1 < f('gap') or H-z-1 < f('gap')): out.append((t, z, V, F, Jm, K)); break
o = np.array(out); np.savez(sys.argv[1], args=json.dumps(a), t=o[:, 0], z=o[:, 1], V=o[:, 2], F=o[:, 3], J=o[:, 4], K=o[:, 5], sec=time.time()-c, steps=k)
print(' '.join('%s=%s' % q for q in a.items()), 'steps', k, 'sec %.0f' % (time.time()-c)); print(' | '.join('%.3f z %.4f V %.5f F %.4f J %.4f' % tuple(q[:5]) for q in o[::max(1, len(o)//12)]), '| end', o[-1])
