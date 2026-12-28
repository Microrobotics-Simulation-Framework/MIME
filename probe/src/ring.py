"""3-D algebra: does a ring in its own cubic edge-spline grid hold the flow through its hole? Loops = curl-free combinations seen on the ring's elements, less slopes of scalar splines."""
import numpy as np
from core import spl
def one(kn, p, x):                                 # dense scalar splines B (value, slope) and partners D of degree p-1
    n = len(kn)-p-1; i, B = spl(kn, p, x); V = np.zeros((2, len(x), n)); r = np.arange(len(x))
    for k in range(p+1): V[0][r, i+k] = B[0][:, k]; V[1][r, i+k] = B[1][:, k]
    q = np.asarray(kn)[1:-1]; m = len(q)-p; i, B = spl(q, p-1, x); D = np.zeros((2, len(x), m))
    for k in range(p): D[0][r, i+k] = B[0][:, k]; D[1][r, i+k] = B[1][:, k]
    return V, D
def loops(br, mult, cells, p=3):
    K = [np.r_[[b[0]]*p, np.repeat(b, [1]+m+[1]), [b[-1]]*p] for b, m in zip(br, mult)]; g = (np.polynomial.legendre.leggauss(p+1)[0]+1)/2; X = np.array([[br[d][c[d]]+t[d]*(br[d][c[d]+1]-br[d][c[d]]) for d in range(3)] for c in cells for t in np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3)])
    F = [one(K[d], p, X[:, d]) for d in range(3)]; T = lambda q: np.einsum('pi,pj,pk->pijk', *q).reshape(len(X), -1); E, C = [], []
    for k in range(3):
        f = [F[m][1 if m == k else 0] for m in range(3)]; v = T([q[0] for q in f]); gr = [T([q[1] if m == d else q[0] for m, q in enumerate(f)]) for d in range(3)]; z = np.zeros_like(v); e = [z]*3; e[k] = v; E.append(np.concatenate(e)); c = [z]*3; c[(k+1) % 3] = gr[(k+2) % 3]; c[(k+2) % 3] = -gr[(k+1) % 3]; C.append(np.concatenate(c))
    G = np.concatenate([T([F[m][0][1 if m == d else 0] for m in range(3)]) for d in range(3)]); rk = lambda M: np.linalg.matrix_rank(M/np.maximum(np.linalg.norm(M, axis=0), 1e-14), tol=1e-8*len(X)**.5); return rk(np.hstack(E))-rk(np.hstack(C))-rk(G)
def ring(nh, mw, p=3, full=False):                 # square ring, sides 1 element, hole nh elements wide, multiplicity mw at the hole's walls
    b = np.arange(nh+3.); m = [mw]+[1]*(nh-1)+[mw]; c = [(i, j, 0) for i in range(nh+2) for j in range(nh+2) if full or not (0 < i <= nh and 0 < j <= nh)]; return loops([b, b, np.array([0., 1.])], [m, m, []], c, p)
if __name__ == '__main__':
    for nh in (1, 2, 3): print('hole', nh, 'elements wide: plain knots', ring(nh, 1), '| walls on double knots', ring(nh, 2), '| full plate (control)', ring(nh, 2, full=True), flush=True)
