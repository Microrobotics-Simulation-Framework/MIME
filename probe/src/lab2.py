"""lab2.py: which helper, and why the own blocks stall. python lab2.py SCENE POINT level [gap]"""
import sys, time, numpy as np, scipy.sparse as sp
from scipy.interpolate import BSpline
import step as st; from lab import *
def bump(a, W, h):                                      # cubic splines on spacing ~h with value and slope nought at both ends: values, slopes at a
    n = max(int(round(W/h)), 3); k = np.concatenate([[0]*3, np.linspace(0, W, n+1), [W]*3]); m = len(k)-4; B = BSpline(k, np.eye(m), 3); return B(a)[:, 2:-2], B(a, 1)[:, 2:-2]
def coarse(L, h, extend=True):
    """smooth room functions on spacing h as amounts of the room's grid; in the coats what costs least energy beside them"""
    F = L.F; G = F.G[0]; W, H = F.K[0][2]; (bx, dx), (by, dy) = bump(G.X[:, 0], W, h), bump(G.X[:, 1], H, h); t = lambda a, b: np.einsum('pi,pj->pij', a, b).reshape(len(a), -1); v, gx, gy = t(bx, by), t(dx, by), t(bx, dy); D = np.empty((G.n, v.shape[1])); n = len(G.X); D[0:3*n:3], D[1:3*n:3], D[2:3*n:3] = v, gx, gy; a = G.across(G.X); D[3*n:] = (a[:, :1]*(gx[G.E[:, 0]]+gx[G.E[:, 1]])+a[:, 1:]*(gy[G.E[:, 0]]+gy[G.E[:, 1]]))/2
    k = L.num[0]; R = np.zeros((L.n, D.shape[1])); R[k[k >= 0]] = D[k >= 0]; R[abs(R) < 1e-12] = 0
    if extend:
        i = np.sort(np.concatenate(L.parts[1:]+[L.rest])); f = st.factor(L.A[i][:, i].tocsr(), True); B = L.A[i]@R; j = np.flatnonzero(abs(B).sum(0) > 0); R[np.ix_(i, j)] = -f(B[:, j]).reshape(len(i), len(j)); f.free()
    d = np.sqrt(np.einsum('ij,ij->j', R, L.A@R)); R = R[:, d > 1e-9*d.max()]/d[d > 1e-9*d.max()]; return sp.csr_matrix(R)
def near(L, b, lo):                                     # the joint block cut to the fade: the coat's functions from depth lo outwards, the room's under them
    F = L.F; G = F.G[b]; X = G.X; d = (np.hypot(*X.T)-F.circ[b]) if F.circ[b] else np.hypot(*np.maximum(abs(X)-F.K[b].max(0), 0).T); c = np.concatenate([np.repeat(d, 3), d[G.E].max(1)]); k = L.num[b][(c > lo) & (L.num[b] >= 0)]; z = np.zeros(L.n); z[k] = 1; P = abs(L.A); P.data[:] = 1; t = P@z > 0; o = np.zeros(L.n, bool); o[L.parts[0]] = True; return np.union1d(k, np.flatnonzero(t & o))
def run(L, todo=None):
    own = L.parts; R = np.sort(np.concatenate([L.rest, own[0]])); C = [np.sort(np.concatenate([L.rest]+own[1:]))]; J = [touch(L, b) for b in range(1, L.F.nb)]; out = {}
    V = dict(plain=lambda: (lambda r: r/L.dia), own=lambda: additive(L, own), own_sweep=lambda: sweep(L, [R]+own[1:]), own_coarse1=lambda: sweep(L, [R]+own[1:], coarse(L, 1.)), own_coarse05=lambda: sweep(L, [R]+own[1:], coarse(L, .5)), fade=lambda: additive(L, [R]+own[1:]+[near(L, b, .35) for b in range(1, L.F.nb)]), joint=lambda: additive(L, [R]+J), joint_sweep=lambda: sweep(L, [R]+J), oneway=lambda: sweep(L, [R]+own[1:], back=False))
    for n in todo or V:
        t = time.perf_counter(); pre = V[n](); m = time.perf_counter()-t; o = cg(L, pre, most=12000); o['made'] = round(m, 3); out[n] = o; print('  %-13s' % n, {k: (v if not isinstance(v, tuple) else (v[0], '%.0e' % v[1], v[2])) for k, v in o.items()}, flush=True)
    print('  sizes of blocks', [len(R)], [len(x) for x in own[1:]], 'joint', [len(j) for j in J], 'fade', [len(near(L, b, .35)) for b in range(1, L.F.nb)], flush=True); return out
if __name__ == '__main__':
    n, p, lev = sys.argv[1], sys.argv[2], float(sys.argv[3]); L = Lab(n, p, lev, gap=float(sys.argv[4]) if len(sys.argv) > 4 else None); print(n, p, lev, sys.argv[4:], 'n', L.n, flush=True); run(L)
