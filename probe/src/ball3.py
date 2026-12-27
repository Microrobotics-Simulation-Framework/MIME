"""the other side in 3-D: ball radius 1, round room radius 3, told push or spin, one step from rest. python ball3.py h out.jsonl"""
import sys, time, json, math, numpy as np, scipy.sparse as sp, scipy.linalg as sl
from other import one
import exact
def pts(r0, r1, nr, k=20):
    g, w = np.polynomial.legendre.leggauss(4); e = np.linspace(r0, r1, nr+1); r = (e[:-1, None]+(g+1)/2*np.diff(e)[:, None]).ravel(); wr = (w/2*np.diff(e)[:, None]).ravel()*r**2 if nr else np.array([1.]); r = r if nr else np.array([r0])
    c, wc = np.polynomial.legendre.leggauss(k); f = 2*np.pi*(np.arange(2*k)+.37)/(2*k); s = np.sqrt(1-c**2); n = np.stack([np.outer(s, np.cos(f)), np.outer(s, np.sin(f)), np.outer(c, 1+0*f)], 2).reshape(-1, 3); wn = np.repeat(wc, 2*k)*np.pi/k
    return (r[:, None, None]*n).reshape(-1, 3), np.outer(wr, wn).ravel(), np.tile(n, (len(r), 1))
PR = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
def tables(X, h, off):
    i0 = [int(math.floor((-3-o)/h))-4 for o in off]; n0 = int(math.ceil(6/h))+7; T, dv = [], [[None]*6 for _ in range(3)]; N = len(X)
    for q, (a, b) in enumerate(PR):
        p = [1, 1, 1]
        if a == b: p[a] = 3
        else: p[a] = p[b] = 2
        A = [one(p[d], X[:, d]-off[d], i0[d], h) for d in range(3)]; ix = [(i, j, k) for i in range(p[0]+1) for j in range(p[1]+1) for k in range(p[2]+1)]; col = np.array([(A[0][2][i]*n0+A[1][2][j])*n0+A[2][2][k] for i, j, k in ix]).T.ravel()+q*n0**3; rw = np.repeat(np.arange(N), len(ix))
        f = lambda d: sp.csr_matrix((np.array([A[0][int(d == 0)][i]*A[1][int(d == 1)][j]*A[2][int(d == 2)][k] for i, j, k in ix]).T.ravel(), (rw, col)), (N, 6*n0**3)); T.append(f(-1)); dv[a][q] = f(b)
        if a != b: dv[b][q] = f(a)
    G = [sum(x for x in r if x is not None) for r in dv]; u = np.unique(np.concatenate([t.indices for t in T])); return [t[:, u] for t in T], [g[:, u] for g in G], u
def poles(X):
    r = np.sqrt((X**2).sum(1)); S = [-3*X[:, k]*np.array([X[:, a]*X[:, b] for a, b in PR])/r**5/(4*np.pi) for k in range(3)]; E = []      # stress of a unit force; of a unit torque
    eps = np.zeros((3, 3, 3)); eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1; eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
    for k in range(3): c = np.einsum('ij,nj->ni', eps[:, k, :], X); E.append(-3/(8*np.pi)*np.array([c[:, a]*X[:, b]+c[:, b]*X[:, a] for a, b in PR])/r**5)
    return np.array(S+E)
def shell(X, r0=.8):
    """forces spread over a shell inside the body, density of degree 0 and 1 in the place: 12 fields"""
    Y, w, nn = pts(r0, r0, 0, 24); w = w/w.sum(); D = np.zeros((12, 6, len(X)))
    for y, v, n in zip(Y, w, nn):
        P = poles(X-y)[:3]
        for d, c in enumerate((1., *n)): D[3*d:3*d+3] += v*c*P
    return D
def run(h, a, KR=(20, 12), off=(.17, .29, .11), share=1e-3):
    t = time.time(); d1 = min(1., a**-.5 if a else 1.); X, W, _ = pts(1., 3., KR[1], KR[0]); X2, W2, _ = pts(1., 1+6*d1, 1) if False else (None, None, None); T, G, u = tables(X, h, off); D = np.concatenate([poles(X), shell(X)]); n = len(u); mu = 1-share; cc = a+share*math.pi**2/9; tr = sum(T[:3]); As = [T[q]-tr/3 for q in range(3)]+[T[q] for q in (3, 4, 5)]; dt = D[:, :3].sum(1)/3; Ad = [D[:, q]-dt for q in range(3)]+[D[:, q] for q in (3, 4, 5)]
    m = n+18; H = np.zeros((m, m))
    for q in range(6): w = W/(2*mu)*(1 if q < 3 else 2); B = As[q].multiply(w[:, None]).tocsr(); H[:n, :n] += (As[q].T@B).toarray(); Z = B.T@Ad[q].T; H[:n, n:] += Z; H[n:, :n] += Z.T; H[n:, n:] += (Ad[q]*w)@Ad[q].T
    for g in G: H[:n, :n] += (g.T@g.multiply((W/cc)[:, None]).tocsr()).toarray()
    Y, WY, nn = pts(1., 1., 0, 40); TY, _, uy = tables(Y, h, off); DY = np.concatenate([poles(Y), shell(Y)]); mp = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (1, 0): 3, (0, 2): 4, (2, 0): 4, (1, 2): 5, (2, 1): 5}; at = np.searchsorted(u, uy); assert (u[np.minimum(at, n-1)] == uy).all()
    out = {}; e = np.eye(3)
    for nm, V in (('push', np.tile(e[0], (len(Y), 1))), ('spin', np.cross(np.tile(e[0], (len(Y), 1)), Y))):
        g = np.zeros(m); 
        for i in range(3):
            for j in range(3): w = WY*V[:, i]*nn[:, j]; g[at] += TY[mp[i, j]].T@w; g[n:] += DY[:, mp[i, j]]@w
        out[nm] = -g                                                  # told speed x traction on the ball, seen from the fluid
    d = np.sqrt(np.maximum(np.diag(H), 1e-14*np.diag(H).max())); H /= d; H /= d[:, None]; K = H.copy(); K[np.diag_indices(m)] += 1e-11; c = sl.cho_factor(K, overwrite_a=True); r = np.stack([out['push'], out['spin']], 1)/d[:, None]; x = sl.cho_solve(c, r)
    for _ in range(3): x += sl.cho_solve(c, r-H@x)
    J = (r*x).sum(0)-.5*(x*(H@x)).sum(0); ex = float(exact.push(1, 3, 1, a)[0]), float(exact.spin(1, 3, 1, a)[0]); return dict(h=h, a=a, n=m, nnz=int(sum((abs(t).T@abs(t)).nnz for t in G[:1])), other=(2*J).tolist(), exact=ex, under=[round(100*(2*J[i]/ex[i]-1), 2) for i in (0, 1)], sec=round(time.time()-t, 1))
if __name__ == '__main__':
    out = open(sys.argv[2], 'a')
    for a in (0., 100., 1e4): d = run(float(sys.argv[1]), a, tuple(map(int, sys.argv[3:5])) or (20, 12)); print(d, flush=True); out.write(json.dumps(d)+'\n'); out.flush()
