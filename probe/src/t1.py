"""card 1: the element. Cubics, slope jump over faces, planted fault, flow-free counts"""
import numpy as np, sys
from wf import *
rng = np.random.default_rng(0)
def jump(M, x):
    """largest jump of value and slope over inner faces at random points, against the largest slope"""
    f = np.where(~M.bf)[0]; out = [0, 0]; big = 0
    for rep in range(3):
        l = rng.dirichlet(np.ones(3), len(f)); p = np.einsum('fa,fai->fi', l, M.X[M.F[f]]); R = []
        for side in range(2):
            t = M.f2t[f, side]; R.append(at(M, x, t, p))
        out[0] = max(out[0], abs(R[0][0] - R[1][0]).max()); out[1] = max(out[1], abs(R[0][1] - R[1][1]).max()); big = max(big, abs(R[0][1]).max())
    return out[0], out[1] / big
def at(M, x, t, p):
    S = M.S[t]; g = M.g[t]                                # n,12,4,3
    lam = np.einsum('nsai,nsi->nsa', g, p[:, None] - S[:, :, 0]); lam[:, :, 0] += 1
    s = lam.min(2).argmax(1); n = np.arange(len(t)); lam, g = lam[n, s], g[n, s]
    N, D, H = bern(lam); C = M.C[t][n[:, None], SUBIDX[s]]; xx = x[M.dofs(t)]
    return np.einsum('nm,nmf,nkf->nk', N, C, xx), np.einsum('nma,nai,nmf,nkf->nki', D, g, C, xx, optimize=True)
if __name__ == "__main__":
    for n, am in [(2, 0), (3, 0), (3, .2), (3, .3)]:
        a = np.linspace(0, 1, n + 1); X, T = lattice([a, a, a]); inn = ((X > 1e-9) & (X < 1 - 1e-9)).all(1)
        M = Mesh(jitter(X, am, 1 / n, inn), T)
        c = rng.standard_normal((3, 4, 4, 4))
        for i, j, k in itertools.product(range(4), repeat=3):
            if i + j + k > 3: c[:, i, j, k] = 0
        from numpy.polynomial.polynomial import polyval3d, polyder
        A = lambda x: np.stack([polyval3d(*x.T, c[k]) for k in range(3)], -1)
        dA = lambda x: np.stack([np.stack([polyval3d(*x.T, polyder(c[k], axis=j)) for j in range(3)], -1) for k in range(3)], -2)
        x = M.interp(A, dA); t = rng.integers(0, M.nt, 500); p = np.einsum('na,nai->ni', rng.dirichlet(np.ones(4), 500), M.P[t])
        v, g = at(M, x, t, p); e = (abs(v - A(p)).max(), abs(g - dA(p)).max())
        r = rng.standard_normal(M.ndof()); j = jump(M, r)
        q = min(3 * abs(M.vol) ** 0) if 0 else (M.rin / np.cbrt(abs(M.vol))).min()
        lm = M.flam[~M.bf].min()
        M.fp = M.fp + .05 * (M.X[M.F[:, 0]] - M.fp); M.setface(); jb = jump(M, r)
        v, g = at(M, x, t, p)
        print(f"n {n} jitter {am}: V {M.nv} E {M.ne} T {M.nt} vol {abs(M.vol).sum():.12f} min/max vol {abs(M.vol).min()/abs(M.vol).max():.3f} least face share {lm:.3f}; cubics value {e[0]:.1e} slope {e[1]:.1e}; jump of value {j[0]:.1e} slope {j[1]:.1e}; PLANTED 5% off line: value {jb[0]:.1e} slope {jb[1]:.1e} (cubics still {abs(g-dA(p)).max():.0e})", flush=True)
