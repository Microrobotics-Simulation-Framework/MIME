"""soft.py: a round soft disc above the floor, ONE step from rest, own truth: holding push for unit mean speeds (x, y, turn). gap= G= rho= dt= N= rule=back|two nosplit=1 (planted)
Law G/2 [(F00-F11)^2 + (F01+F10)^2] from the undeformed shape: a backward step is a drop of viscosity G dt; 'two' = parts .75, .25 of the step (middle, then backward)."""
import sys, json, os, numpy as np, scipy.sparse as sp, se, scene10 as sc
class LayS(se.Lay):
    soft = 1
    def points(s, q):
        X = super().points(q); s.nout = len(X); c = q[0, :2]; R = s.R[0]; m = s.N+1; out = [X]; k = X.reshape(len(X), m, m, 2)
        sk = [e for E in (k[:, :, 0], k[:, :, -1]) for e in E[(abs(np.hypot(*(E-c).transpose(2, 0, 1))-R) < 1e-10).all(1)]]   # element edges on the skin
        an = lambda e: (np.arctan2(e[s.N//2, 0]-c[0], -(e[s.N//2, 1]-c[1]))) % (2*np.pi); sk = [e if np.cross(np.r_[e[0]-c, 0], np.r_[e[-1]-c, 0])[2] > 0 else e[::-1] for e in sk]; sk.sort(key=an); n = len(sk); assert n % 4 == 0, n; h = n//4; t = (s.x+1)/2; a = .3*R   # inner square, its corners at every quarter of the skin's edges
        C = np.array([[1, -1], [1, 1], [-1, 1], [-1, -1]])*a; st = h//2                                  # edge 0 starts at the bottom's middle
        rnd = lambda z: z*np.sqrt(1-.4*z[..., ::-1]**2/a**2)              # rounder, so that no ray cuts a side
        def sq(u): u = (u+st) % n; j = np.minimum((u/h).astype(int), 3); w = (u/h-j)[:, None]; return c+rnd(C[(j-1) % 4]*(1-w)+C[j]*w)
        for i, e in enumerate(sk):
            Qk = sq(i+t*(1-1e-15)); b = np.array([0, .45, .8, .95, 1.])
            for b0, b1 in zip(b[:-1], b[1:]): r = b0+(b1-b0)*t; out.append((Qk[:, None]*(1-r)[None, :, None]+e[:, None]*r[None, :, None]).reshape(1, -1, 2))
        for i in range(h):
            for j in range(h): gx, gy = np.meshgrid(-a+2*a*(i+t)/h, -a+2*a*(j+t)/h, indexing='ij'); out.append((c+rnd(np.stack([gx, gy], -1))).reshape(1, -1, 2))
        s.ins = np.arange(sum(map(len, out))) >= s.nout; return np.concatenate(out)
    def build(s, q0):
        super().build(q0)
        if getattr(s, 'nosplit', 0): return
        s.cop = s.cop.copy(); u, i = np.unique(s.cop[s.ins], return_inverse=True); s.cop[s.ins] = s.np+i.reshape(s.cop[s.ins].shape); u, i = np.unique(s.cop, return_inverse=True); s.cop = i.reshape(s.cop.shape); s.np = len(u)
def solve(gap, G, rho=100., dt=.05, N=6, rule='back', nosplit=0, R=.8, mu=1., x=4.03, lay='F'):
    LayS.nosplit = nosplit; d = dict(bodies=[{'R': R}], room=[8, 6], q0=[[x, R+gap, 0.]], move=dict(kind='free')); q = np.array(d['q0']); L = LayS(d, N, lay); F = se.Flow(L, 1., 1.); X = L.nodes(q); Xe = X[L.con]; n = L.nv; ins = L.ins[:, None]
    w, dx, dy = F.geo(X); V = L.V; Q = L.Q; T = lambda A, B, c: np.matmul((A*(w*c)[..., None]).transpose(0, 2, 1), B); one = np.ones_like(w); Vb = np.broadcast_to(V, dx.shape); Qb = np.broadcast_to(Q, (L.ne,)+Q.shape); nl = F.nl; k = 2*nl+Q.shape[1]; i, j, p = slice(0, nl), slice(nl, 2*nl), slice(2*nl, k)
    def mat(c, kind):
        K = np.zeros((L.ne, k, k)); c = one*c
        if kind == 'M': K[:, i, i] = K[:, j, j] = T(Vb, Vb, c)
        elif kind == 'K': K[:, i, i] = 2*T(dx, dx, c)+T(dy, dy, c); K[:, j, j] = T(dx, dx, c)+2*T(dy, dy, c); K[:, i, j] = T(dy, dx, c); K[:, j, i] = T(dx, dy, c)
        else: K[:, i, p] = -T(dx, Qb, c); K[:, j, p] = -T(dy, Qb, c); K[:, p, i] = K[:, i, p].transpose(0, 2, 1); K[:, p, j] = K[:, j, p].transpose(0, 2, 1)
        return sp.csr_matrix((K.ravel(), (F.ii, F.jj)), (F.nt, F.nt))
    M, K, C, B = mat(rho, 'M'), mat(mu*~ins, 'K'), mat(G*ins, 'K'), mat(1., 'B'); fix = np.zeros(F.nt, bool); fix[L.wall] = fix[L.wall+n] = True; fix[2*n] = True; f = np.flatnonzero(~fix); r = X-q[0, :2]
    Z = np.zeros((F.nt, 3)); Z[:n, 0] = 1; Z[n:2*n, 1] = 1; Z[:n, 2] = -r[:, 1]; Z[n:2*n, 2] = r[:, 0]; Mi = mat(1.*ins, 'M'); D = Mi@Z; A = Z.T@D; D = D@np.linalg.inv(np.diag(np.diag(A)))   # D: loads of unit drives; D.T u: the mean speeds
    def hold(S, load, mean):                         # solve S u = load + D drive with the means told
        U = np.zeros((F.nt, load.shape[1]+3)); U[f] = F_lin(S[f][:, f], np.column_stack([load[f], D[f]])); a = D.T@U; dr = np.linalg.solve(a[:, -3:], mean-a[:, :-3]); return U[:, :-3]+U[:, -3:]@dr, dr
    
    def F_lin(A, B):                                 # rows and columns scaled, direct solve, then repeated on the leftover till it stops falling
        dv = np.sqrt(np.maximum(abs(A).max(1).toarray().ravel(), 1e-300)); W = sp.diags(1/dv); As = (W@A@W).tocsc(); lu = se.sla.splu(As, permc_spec='COLAMD', diag_pivot_thresh=1.); Bs = W@B; x = lu.solve(Bs); best = 1e9
        for _ in range(6):
            r = Bs-As@x; e = (np.linalg.norm(r, axis=0)/np.linalg.norm(Bs, axis=0).clip(1e-300)).max()
            if e > .3*best or e < 1e-14: break
            best = e; x = x+lu.solve(r)
        solve.left = e; return W@x
    m = rho*np.diag(np.diag(A)); I = np.eye(3); z0 = np.zeros((F.nt, 3))
    if rule == 'back': u, dr = hold(M/dt+K+dt*C+B, z0, I); P = dr-m/dt if rho else dr
    else:
        t1, t2 = .75*dt, .25*dt; y, d1 = hold(2*M/t1+K+t1/2*C+B, z0, I/2); v = 2*y; v[2*n:] = 0; y[2*n:] = 0; u, d2 = hold(M/t2+K+t2*C+B, M@v/t2-t1*(C@y), I); P = (t1*d1+t2*d2)/dt-m/dt      # mean over the step: push given less the body's gain
    return P, F.nt
if __name__ == '__main__':
    o = dict(a.split('=') for a in sys.argv[1:]); P, nt = solve(float(o['gap']), float(o['G']), float(o.get('rho', 100)), float(o.get('dt', .05)), int(o.get('N', 6)), o.get('rule', 'back'), int(o.get('nosplit', 0)), lay=o.get('lay', 'F')); print(o, nt, 'diag', np.diag(P).round(4).tolist(), 'x-turn %.4f' % P[0, 2], 'symmetry %.1e' % (abs(P-P.T).max()/abs(P).max()), flush=True)
    if o.get('tag'): os.makedirs('out', exist_ok=True); json.dump(dict(o=o, P=P.tolist()), open('out/%s.json' % o['tag'], 'w'))
