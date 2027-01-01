# reference: fitted mesh, speed cubic, pressure quadratic, curved sides; one line per scene
import sys, json, time, numpy as np, scipy.sparse as sp
from outl import *; from scene import scene
from msh import refine
def gauss(n): x, w = np.polynomial.legendre.leggauss(n); return (x+1)/2, w/2
def nodes3(): 
    return np.array([[0,0],[1,0],[0,1],[1/3,0],[2/3,0],[2/3,1/3],[1/3,2/3],[0,2/3],[0,1/3],[1/3,1/3]])
def mono(x, k, d=0):
    P = [(i, j) for s in range(k+1) for j in range(s+1) for i in [s-j]]; X, Y = x[:, 0], x[:, 1]
    f = lambda t, n: t**n if n >= 0 else 0*t
    if d == 0: return np.stack([f(X, i)*f(Y, j) for i, j in P], 1)
    return np.stack([i*f(X, i-1)*f(Y, j) for i, j in P], 1), np.stack([j*f(X, i)*f(Y, j-1) for i, j in P], 1)
N2 = np.array([[0,0],[1,0],[0,1],[.5,0],[.5,.5],[0,.5]])
def solve(sc, f, a, deep=1e-4):
    bodies = sc['bodies']; W, H = sc['room']; gap = sc['gap']
    C = np.concatenate([corners(b) for b in bodies]+[np.zeros((0, 2))])
    def h(x):
        ds = [dist(b, x) for b in bodies]; wl = np.minimum.reduce([x[:, 0], W-x[:, 0], x[:, 1], H-x[:, 1]]); ds.append(np.maximum(wl, 0))
        S = np.sort(np.stack(ds), 0); r = np.minimum(.3, .55*(S[0]+S[1])+1e-9)
        for b in bodies:
            for s in b:
                if s[0] == 'A': r = np.minimum(r, .25*s[2]+.5*dist([s], x))
        if len(C):
            rc = np.min(np.linalg.norm(x[:, None]-C[None], axis=2), 1); r = np.minimum(r, deep*gap+.5*rc)
        if a: r = np.minimum(r, .6/np.sqrt(a)+.6*S[0])
        return f*r
    pts = []; seg = []; arcs = []; n0 = 0
    wall = poly([(0, 0), (W, 0), (W, H), (0, H)]); holes = []
    for k, b in enumerate([wall]+bodies):
        P = cut(b, h); Q = np.concatenate([p[:-1] for p in P]); n = len(Q); pts.append(Q)
        seg += [(n0+i, n0+(i+1) % n) for i in range(n)]
        for s, p in zip(b, P): arcs += [s if s[0] == 'A' else None]*(len(p)-1)
        n0 += n
        if k: holes.append(sc['hole'][k-1])
    V, T = refine(np.concatenate(pts), np.array(seg), holes, h)
    nv = len(V); own = np.full(nv, -1); i0 = 0
    for k, p in enumerate(pts): own[i0:i0+len(p)] = k; i0 += len(p)
    E = np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1); U, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.reshape(-1, 3); ne = len(U)
    mid = (V[U[:, 0]]+V[U[:, 1]])/2; bed = np.full(ne, -1); key = {tuple(sorted(s)): i for i, s in enumerate(seg)}
    for i, u in enumerate(map(tuple, U)):
        j = key.get(u)
        if j is not None:
            bed[i] = own[u[0]]; s = arcs[j]
            if s is not None: r = mid[i]-s[1]; mid[i] = s[1]+s[2]*r/np.linalg.norm(r)
    G = np.concatenate([V[T], mid[inv]], 1)                      # geometry nodes (6)
    nt = len(T); flip = T != np.roll(T, -1, 1); rev = np.stack([T[:, 0] > T[:, 1], T[:, 1] > T[:, 2], T[:, 2] > T[:, 0]], 1)
    ev = nv+2*inv; D3 = np.concatenate([T, np.stack([ev[:, 0]+rev[:, 0], ev[:, 0]+1-rev[:, 0], ev[:, 1]+rev[:, 1], ev[:, 1]+1-rev[:, 1], ev[:, 2]+rev[:, 2], ev[:, 2]+1-rev[:, 2]], 1), nv+2*ne+np.arange(nt)[:, None]], 1)
    D2 = np.concatenate([T, nv+inv], 1); n3 = nv+2*ne+nt; n2 = nv+ne
    C2 = np.linalg.inv(mono(N2, 2)); C3 = np.linalg.inv(mono(nodes3(), 3))
    X3 = np.zeros((n3, 2)); X3[D3.ravel()] = np.einsum('qi,tix->tqx', mono(nodes3(), 2)@C2, G).reshape(-1, 2)
    who = np.full(n3, -1); who[:nv] = own
    for i in np.nonzero(bed >= 0)[0]: who[nv+2*i:nv+2*i+2] = bed[i]
    x, w = gauss(6); q = np.stack([np.repeat(x, 6), (1-np.repeat(x, 6))*np.tile(x, 6)], 1); wq = np.repeat(w*(1-x), 6)*np.tile(w, 6)
    g2 = [m@C2 for m in mono(q, 2, 1)]; J = np.stack([np.einsum('qi,tix->tqx', g, G) for g in g2], 3); det = J[..., 0, 0]*J[..., 1, 1]-J[..., 0, 1]*J[..., 1, 0]
    assert det.min() > 0, det.min()
    iJ = np.stack([np.stack([J[..., 1, 1], -J[..., 0, 1]], -1), np.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2)/det[..., None, None]
    p3 = mono(q, 3)@C3; g3 = np.stack([m@C3 for m in mono(q, 3, 1)], 0); g = np.einsum('dqi,tqdx->tqix', g3, iJ, optimize=True); p2 = mono(q, 2)@C2; w_ = det*wq
    gw = g*w_[..., None, None]; Kxx = np.einsum('tqi,tqj->tij', gw[..., 0], g[..., 0], optimize=True); Kyy = np.einsum('tqi,tqj->tij', gw[..., 1], g[..., 1], optimize=True); Kxy = np.einsum('tqi,tqj->tij', gw[..., 1], g[..., 0], optimize=True)
    M = np.einsum('tq,qi,qj->tij', w_, p3, p3, optimize=True)*a; B = np.einsum('qi,tqjx->tijx', p2, gw, optimize=True)
    I = np.repeat(D3, 10, 1).ravel(); Jc = np.tile(D3, (1, 10)).ravel()
    S = lambda A, r, c, R, K: sp.csr_matrix((A.ravel(), (r, c)), (R, K))
    Aq = sp.bmat([[S(2*Kxx+Kyy+M, I, Jc, n3, n3), S(Kxy, I, Jc, n3, n3)], [S(Kxy.transpose(0, 2, 1), I, Jc, n3, n3), S(Kxx+2*Kyy+M, I, Jc, n3, n3)]]).tocsr()
    I2 = np.repeat(D2, 10, 1).ravel(); J2 = np.tile(D3, (1, 6)).ravel()
    Bq = sp.hstack([S(B[..., 0], I2, J2, n2, n3), S(B[..., 1], I2, J2, n2, n3)]).tocsr()
    nb = len(bodies); mot = []
    for k in sc['move']:
        c = sc['mid'][k]; m = who == k+1
        for z in range(3):
            u = np.zeros((2, n3)); 
            if z < 2: u[z, m] = 1
            else: u[0, m] = -(X3[m, 1]-c[1]); u[1, m] = X3[m, 0]-c[0]
            mot.append(u.ravel())
    U0 = np.array(mot).T; fix = np.concatenate([who >= 0]*2); fr = np.nonzero(~fix)[0]
    Bf = Bq[1:]; KK = sp.bmat([[Aq[fr][:, fr], Bf[:, fr].T], [Bf[:, fr], None]]).tocsr(); rhs = -np.concatenate([(Aq@U0)[fr], Bf@U0])
    import pypardiso; KK = KK+sp.csr_matrix(KK.shape); KK.sort_indices(); ps = pypardiso.PyPardisoSolver(mtype=11); s = ps.solve(KK, rhs); res = abs(KK@s-rhs).max(); ps.free_memory(everything=True)
    U0[fr] = s[:len(fr)]; R = U0.T@(Aq@U0)
    return R, dict(tri=nt, res=float(res), n=KK.shape[0], minang=0)
if __name__ == '__main__':
    for arg in sys.argv[1:]:
        o = dict(kv.split('=') for kv in arg.split(',')); t = time.time()
        sc = scene(o); R, i = solve(sc, float(o.get('f', .8)), float(o.get('a', 0)), float(o.get('deep', 1e-4)))
        print(json.dumps(dict(kind='ref', **o, R=R.tolist(), **i, sec=round(time.time()-t, 1))), flush=True)
