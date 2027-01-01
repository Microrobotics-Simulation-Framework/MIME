"""stage1.py: the carrying solve (unsymmetric, two flows at once): steps of GMRES with no factor of the whole. Helpers: each pair of unknowns by itself; small squares over all grids (both flows together), with and without a coarse grid; the mass alone, solved exactly. python stage1.py OUT.json SCENE POINT level [STEPS]"""
import sys, json, time, numpy as np, scipy.sparse as sp
import form as fo, step as st, scene10 as sc; from lab import scene
import lab2
class Got(Exception): pass
def system(n, p, lev, steps, dt=.05):
    """the second pass's system of step `steps`, its own load, direct answer"""
    d, rho, F = scene(n, p, lev); M = st.March(F, d['q0'], sc.pose(d), sc.rate(d), alarm=False); k = [0]; old = st.told_solve; o = {}
    def ts(A, load, told, val, spd, U=None, c=None):
        x, r = old(A, load, told, val, spd, U, c)
        if not spd: k[0] += 1; o.update(A=A.tocsr(), x=x[:, 0].copy(), load=load[:, 0].copy(), told=told)
        return x, r
    st.told_solve = ts
    for i in range(steps): M.advance(dt)
    st.told_solve = old; n_ = F.n; fr = np.setdiff1d(np.arange(n_), F.told); g = np.r_[fr, fr+n_]; A = o['A']; x = o['x']; y = np.zeros(2*n_); y[o['told']] = x[o['told']]; b = (o['load']-A@y)[g]; return d, rho, F, M, fr, A[g][:, g].tocsr(), b, x[g]
def gmres(A, b, pre, size, x0, tols=(1e-3, 1e-6, 1e-10), most=250):
    V, Z, H = [], [], np.zeros((most+1, most)); be = np.linalg.norm(b); V.append(b/be); T = list(tols); o = {}; e0 = size(x0)
    for k in range(most):
        z = pre(V[k]); w = A@z; Z.append(z)
        for _ in range(2):
            for j in range(k+1): h = V[j]@w; H[j, k] += h; w = w-h*V[j]
        H[k+1, k] = np.linalg.norm(w); V.append(w/H[k+1, k])
        if k % 2 or k < 30:
            e = np.zeros(k+2); e[0] = be; y = np.linalg.lstsq(H[:k+2, :k+1], e, rcond=None)[0]; x = np.stack(Z, 1)@y; r = size(x-x0)/e0
            while T and r < T[0]: o['%g' % T.pop(0)] = k+1
            if not T: return o
    o['left'] = float(r); return o
if __name__ == '__main__':
    out, n, p, lev = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); steps = int(sys.argv[5]) if len(sys.argv) > 5 else 8; d, rho, F, M, fr, A, b, x = system(n, p, lev, steps); m = len(fr); c = F.place(M.q); pos = np.full(F.n, -1); pos[fr] = np.arange(m); X = np.full((m, 2), np.nan)
    for a in range(F.nb): G = F.G[a]; q = M.q[a-1] if a else np.zeros(3); C, S = np.cos(q[2]), np.sin(q[2]); Y = G.X@np.array([[C, S], [-S, C]])+q[:2]; P = np.concatenate([np.repeat(Y, 3, 0), Y[G.E].mean(1)]); k = F.num[a]; k2 = pos[k[k >= 0]]; X[k2] = P[k >= 0]
    Ms = M.M0[fr][:, fr].tocsr(); size = lambda z: np.sqrt(z[:m]@(Ms@z[:m])+z[m:]@(Ms@z[m:])); o = dict(scene=n, point=p, level=lev, n=m, nnz=int(A.nnz), check=float(np.linalg.norm(A@x-b)/np.linalg.norm(b))); print(o, flush=True)
    i = np.arange(m); D = np.stack([np.stack([A[i, i], A[i, i+m]], -1), np.stack([A[i+m, i], A[i+m, i+m]], -1)], 1).reshape(2, 2, m) if False else None; a11, a12, a21, a22 = A.diagonal(), A[:m, m:].diagonal(), A[m:, :m].diagonal(), A[m:, m:].diagonal(); a22 = a11[m:]; a11 = a11[:m]; de = a11*a22-a12*a21; pairs = lambda r: np.concatenate([(a22*r[:m]-a12*r[m:])/de, (-a21*r[:m]+a11*r[m:])/de])
    h, W, Hh = .5*lev, *F.K[0][2]; sets = []
    for u in np.linspace(0, W, int(round(W/h))+1):
        i0 = np.flatnonzero(abs(X[:, 0]-u) <= h+1e-9)
        for v in np.linspace(0, Hh, int(round(Hh/h))+1):
            s = i0[abs(X[i0, 1]-v) <= h+1e-9]; len(s) and sets.append(np.r_[s, s+m])
    inv = [np.linalg.inv(A[s][:, s].toarray()) for s in sets]; rest = np.isnan(X[:, 0]); w = np.r_[rest, rest].astype(float); cover = np.bincount(np.concatenate(sets), minlength=2*m); ow = 1/np.maximum(cover, 1)
    def sq(r):
        z = w*pairs(r)
        for s, B in zip(sets, inv): z[s] += ow[s]*(B@r[s])
        return z
    class L_: pass
    L = L_(); L.F = F; L.n = m; L.num = [np.where(k >= 0, pos[np.maximum(k, 0)], -1) for k in F.num]; L.parts = [np.sort(k[k >= 0]) for k in L.num]; L.rest = np.setdiff1d(np.arange(m), np.concatenate(L.parts)); L.A = (Ms+M.hist[-1].get('K', 0*Ms)).tocsr() if False else Ms; R = lab2.coarse(L, .5*lev); RR = sp.block_diag([R, R], 'csr'); Ac = (RR.T@A@RR).toarray(); Ai = np.linalg.inv(Ac)
    def sqc(r): z = RR@(Ai@(RR.T@r)); return z+sq(r-A@z)
    fM = st.factor(Ms, True); mi = np.linalg.inv(np.array([[.5, .5], [-.5, .5]]))
    def mass(r): y = np.ravel(fM(r[:m])), np.ravel(fM(r[m:])); return np.concatenate([mi[0, 0]*y[0]+mi[0, 1]*y[1], mi[1, 0]*y[0]+mi[1, 1]*y[1]])
    o['numbers'] = int(sum(len(s)**2 for s in sets))
    for nm, pre in (('pairs', pairs), ('mass exact', mass), ('squares', sq), ('squares+coarse', sqc)): t = time.time(); o[nm] = gmres(A, b, pre, size, x); print('  %-15s' % nm, o[nm], '%.1f s' % (time.time()-t), flush=True); json.dump(o, open(out, 'w'))
