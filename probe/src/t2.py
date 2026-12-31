"""counts: numbers of the cubic with continuous slope on one split tetrahedron; flow-free combinations; spectrum with skins told"""
import numpy as np, sys, scipy.linalg as sl
from wf import *
def local28(seed):
    r = np.random.default_rng(seed); M = Mesh(r.standard_normal((4, 3)), [[0, 1, 2, 3]]); rows = []
    fc = {}
    for s, S in enumerate(SUB):
        for m in range(4): fc.setdefault(tuple(sorted(S[:m] + S[m + 1:])), []).append((s, m))
    for f, l in fc.items():
        if len(l) < 2: continue
        for rep in range(8):
            w = r.dirichlet(np.ones(3)); R = []
            for s, m in l:
                lam = np.zeros((1, 4)); lam[0, [SUB[s].index(v) for v in f]] = w
                D = bern(lam)[1][0]; row = np.zeros((3, 91)); np.add.at(row, (slice(None), SUBIDX[s]), (D @ M.g[0, s]).T); R.append(row)
            rows.append(R[0] - R[1])
    sv = np.linalg.svd(np.concatenate(rows), compute_uv=False); sv = np.concatenate([sv, np.zeros(91 - len(sv))]) if len(sv) < 91 else sv
    return (sv < 1e-10 * sv[0]).sum(), sv[62] / sv[0], sv[63] / sv[0]
def spec(K, fr=None):
    if fr is not None: K = K[fr][:, fr]
    K = K.toarray(); d = np.sqrt(np.diag(K)); return sl.eigh(K / d[:, None] / d, eigvals_only=True, check_finite=False)
if __name__ == "__main__":
    print("local space: dimension, last kept, first dropped", local28(1), local28(2), flush=True)
    for n, am in [(1, 0), (2, 0), (2, .15), (3, 0), (3, .15)] + ([(4, 0), (4, .15)] if len(sys.argv) > 1 else []):
        a = np.linspace(0, 1, n + 1); X, T = lattice([a, a, a]); inn = ((X > 1e-9) & (X < 1 - 1e-9)).all(1)
        if am: X = jitter(X, am, 1 / n, np.ones(len(X), bool))       # outer corners too: nothing special about planes
        M = Mesh(X, T); N = M.ndof()
        if N < 6500:
            e = spec(assemble(M, 1.)); z = (e < 1e-11).sum()
            print(f"n {n} jitter {am} V {M.nv} E {M.ne} N {N} = {N/M.nv:.1f} a corner; NOTHING TOLD: flow-free {z} (last {e[z-1]:.1e}, next {e[z]:.1e}); others: cond {e[-1]/e[z]:.2e}, share below 1e-6 {((e>1e-11)&(e<1e-6)).sum()}, 1e-4 {((e>1e-11)&(e<1e-4)).sum()}, 1e-2 {((e>1e-11)&(e<1e-2)).sum()}", flush=True)
        fr = np.setdiff1d(np.arange(N), M.skin(lambda P: np.ones(P.shape[:-1], bool)))
        if len(fr):
            e = spec(assemble(M), fr); print(f"      SKIN TOLD: free {len(fr)}, least {e[0]:.2e} {e[1]:.2e} cond {e[-1]/e[0]:.2e}, below 1e-6 {(e<1e-6).sum()} 1e-4 {(e<1e-4).sum()} 1e-2 {(e<1e-2).sum()}", flush=True)
