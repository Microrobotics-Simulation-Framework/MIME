"""Lattice size, depth, the transpose identity, the coupled first-moment step."""
import sys, numpy as np
from gs2d import *
which = sys.argv[1]
if which == 'N':
    print('N | leaves dofs | J fac smooth, white, condS, largest positive off-diagonal | F fac smooth, white, condS')
    for N in (4, 6, 8, 10, 12):
        M = make(N, 0, 'centre', np.radians(40), 1e-3)
        sJ, sF = Start(M, 'J'), Start(M, 'F')
        o = []
        for st in (sJ, sF):
            for kind in ('smooth', 'white'):
                g = data(sJ, kind)
                ur, strength, cS = reference(sJ, g)
                u = st.apply(g)
                o.append(np.sqrt(u @ sJ.Kh @ u / (ur @ sJ.Kh @ ur)))
        print('%d | %d %d | %.3f %.3f %.1e %.2f | %.3f %.3f %.1e' % (N, M.nl, len(sJ.dg), o[0], o[1], sJ.condS, sJ.offpos, o[2], o[3], sF.condS), flush=True)
if which == 'L':
    print('L | leaves dofs | J fac smooth, white, condS | F fac smooth, white, condS | coupled J fac smooth (8 digits) against plain | transpose error, B T g - g')
    for L in (0, 1, 2, 3):
        M = make(6, L, 'fine', np.radians(40), 1e-3)
        sJ, sF, sC = Start(M, 'J'), Start(M, 'F'), Start(M, 'J', coupled=True)
        o = []
        for st in (sJ, sF):
            for kind in ('smooth', 'white'):
                g = data(sJ, kind)
                ur, strength, cS = reference(sJ, g)
                u = st.apply(g)
                o.append(np.sqrt(u @ sJ.Kh @ u / (ur @ sJ.Kh @ ur)))
        g = data(sJ, 'smooth')
        ur, strength, cS = reference(sJ, g)
        up, uc = sJ.apply(g), sC.apply(g)
        Er = ur @ sJ.Kh @ ur
        fp, fc = np.sqrt(up @ sJ.Kh @ up / Er), np.sqrt(uc @ sJ.Kh @ uc / Er)
        rng = np.random.default_rng(5)
        terr = 0.0
        for rep in range(3):
            f = rng.standard_normal(len(sJ.dg))
            gg = sJ.Bh @ rng.standard_normal(len(sJ.dg))
            # <T g, f> against <g, T' f>
            a, b = sJ.apply(gg) @ f, gg @ sJ.applyT(f)
            terr = max(terr, abs(a - b) / (np.linalg.norm(sJ.apply(gg)) * np.linalg.norm(f)))
        # the read returns the multiplier:  T'(B' p) = p up to the fixed leaf's constant
        p = rng.standard_normal(3 * M.nl)
        p[0::3] -= p[3 * sJ.g]
        pr = sJ.applyT(sJ.Bh.T @ p)
        rd = np.abs(pr - p).max() / np.abs(p).max()
        import scipy.sparse as sp
        from scipy.sparse.linalg import splu
        fill = []
        for st in (sJ, sF):
            S = st.B0s @ st.Minv @ st.B0s.T
            S = S[np.ix_(st.keep, st.keep)]
            pat = sp.csc_matrix((np.abs(S) > 0).astype(float) + M.nl * sp.eye(M.nl - 1))
            lu = splu(pat, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0)
            fill += [(np.abs(S) > 0).sum() / M.nl, lu.L.nnz / M.nl]
        print('%d | %d %d | %.3f %.3f %.1e | %.3f %.3f %.1e | %.8f %.8f | %.1e %.1e | entries a leaf: J matrix %.1f factor %.1f, F matrix %.1f factor %.1f' % (L, M.nl, len(sJ.dg), o[0], o[1], sJ.condS, o[2], o[3], sF.condS, fc, fp, terr, rd, *fill), flush=True)
