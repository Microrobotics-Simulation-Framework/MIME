"""How much of the force error of one solve goes if functions are added near the body? Nodes, flows and the exact map are box3.py's (key solve=, cure=KIND:NUMBER:WHERE,...).
KIND filmN: the form's own profiles across the layer (all its lengths) x splines of the body's lattice N times finer x three directions; plainN: no profile.
WHERE: old, push: kept where that flow bends most (its squared slopes over the function's support); calm: where the old flow bends least among those touching the wall (control: must do little).
e = form less exact, w the same for the push alone; both are fitted by the added functions alone in the solve's own energy: force error left = a(e, w) - b_e N^-1 b_w (the form's functions are not moved again, so the full solve can gain more)."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sl, time
from numba import njit
import fitx, lean


@njit(cache=False)
def cols(Y, G, i, cell, half, col, ptr, idx, val):
    U, V, W = np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((3, 2)); ns = G.shape[1]; q = 0
    for z in range(len(Y)):
        a, b, c = np.floor(Y[z, 0]/cell), np.floor(Y[z, 1]/cell), np.floor(Y[z, 2]/cell); fitx.quadr(Y[z, 0]/cell-a, U); fitx.quadr(Y[z, 1]/cell-b, V); fitx.quadr(Y[z, 2]/cell-c, W); i0, j0, k0 = int(a)+half[0], int(b)+half[1], int(c)+half[2]; ptr[z] = q
        if i0 < 0 or j0 < 0 or k0 < 0 or i0+2 >= col.shape[0] or j0+2 >= col.shape[1] or k0+2 >= col.shape[2]: continue
        for x in range(3):
            for y in range(3):
                for t in range(3):
                    s = col[i0+x, j0+y, k0+t]
                    if s < 0: continue
                    f = U[x, 0]*V[y, 0]*W[t, 0]; g_ = (U[x, 1]*V[y, 0]*W[t, 0]/cell, U[x, 0]*V[y, 1]*W[t, 0]/cell, U[x, 0]*V[y, 0]*W[t, 1]/cell)
                    for l in range(ns):
                        for d in range(3):
                            if d == i: continue
                            k = 3-i-d; v = g_[k]*G[z, l, 0]+f*G[z, l, 1+k]; idx[q] = (s*3+d)*ns+l          # speed = slope x direction d: along d+1: + slope along d+2; along d+2: - slope along d+1
                            if (d+1) % 3 == i: val[q] = v
                            else: val[q] = -v
                            q += 1
    ptr[len(Y)] = q


def matrix(ty, xd, cm, D, l, o):
    """the solve's own matrix over the unknown nodes of one component"""
    sh = ty.shape; m = ty == 0; m[[0, -1]] = m[:, [0, -1]] = m[:, :, [0, -1]] = False; num = np.full(sh, -1); num[m] = np.arange(m.sum()); I = np.nonzero(m); A = [D[1][I[1]]*D[2][I[2]], D[0][I[0]]*D[2][I[2]], D[0][I[0]]*D[1][I[1]]]; dg = cm*A[0]*D[0][I[0]]+xd[m]; R, C, V = [], [], []
    for q in range(3):
        for sg in (-1, 1):
            J = list(I); J[q] = I[q]+sg; J = tuple(J); w = A[q]/l[q][I[q]-(sg < 0)]; t = ty[J]; w2 = np.where((t == 2) & (q != o), 2*w, w); dg = dg+w2; k = num[J]; ok = k >= 0; R.append(num[I][ok]); C.append(k[ok]); V.append(-w[ok])
    n = int(m.sum()); R.append(np.arange(n)); C.append(np.arange(n)); V.append(dg); return m, sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (n, n))


def run(kinds, body, room, Q, H, D_, L, P, Ty, D, lnk, cm, e, ew, old, w, exact, name):
    from scipy.interpolate import RegularGridInterpolator as RG; t0 = time.time(); out = {}; AA = [matrix(Ty.ty[i], Ty.xd[i], cm, D[i], lnk[i], i) for i in range(3)]; Ie = [RG(P[i], old[i], bounds_error=False, fill_value=0.) for i in range(3)]; Iw = [RG(P[i], w[i], bounds_error=False, fill_value=0.) for i in range(3)]
    tot = sum(float(e[i][AA[i][0]]@(AA[i][1]@ew[i][AA[i][0]])) for i in range(3)); ee, ww = [sum(float(v[i][AA[i][0]]@(AA[i][1]@v[i][AA[i][0]])) for i in range(3)) for v in (e, ew)]
    for kd in kinds.split(','):
        kind, num, where = kd.split(':'); I = Iw if where == 'push' else Ie; sg = -1. if where == 'calm' else 1.
        def bend(X): Y = (X-body.c)@Q; o = 0.; q = .01*np.eye(3); o = sum((((I[i](Y+q[j])-I[i](Y-q[j]))/.02)**2) for i in range(3) for j in range(3)); return o if sg > 0 else 1/(1+o)
        Es = [fitx.Extra('film1', body, H, .75, L, None, 100000, bend, room, Q)]*('film1+' in kind); base = Es[0].n if Es else 0; Es = Es+([] if kind == 'film1+' else [fitx.Extra(kind.replace('film1+', ''), body, H, D_, L, None, int(num), bend, room, Q)]); nE = sum(E.n for E in Es); N = np.zeros((nE, nE)); be, bw = np.zeros(nE), np.zeros(nE)
        for i in range(3):
            m, A = AA[i]; ix = np.nonzero(m); Y = np.stack([P[i][j][ix[j]] for j in range(3)], 1); hits = []
            for E in Es:
                k = np.floor(Y/E.cell).astype(int)+E.half; ok = np.all((k >= 0) & (k+2 < np.array(E.col.shape)), 1) & np.all(np.abs(Y) < H+E.D, 1); hit = np.zeros(len(Y), bool); kk = k[ok]; h_ = np.zeros(len(kk), bool)
                for a in range(3):
                    for b in range(3):
                        for c in range(3): h_ |= E.col[kk[:, 0]+a, kk[:, 1]+b, kk[:, 2]+c] >= 0
                hit[ok] = h_; hits.append(hit)
            id_ = np.nonzero(np.logical_or.reduce(hits))[0]; As = A[:, id_]; near = A[id_][:, id_]; be_, bw_ = As.T@e[i][m], As.T@ew[i][m]; Cs = []
            for E, hit in zip(Es, hits):
                parts = []
                for p in np.array_split(np.arange(len(id_)), len(id_)//50000+1):
                    g = hit[id_[p]]; q_ = id_[p][g]; pt = np.zeros(len(q_)+1, np.int64); nm = len(q_)*54*E.ns+1; jj, vv = np.zeros(nm, np.int32), np.zeros(nm)
                    if len(q_): cols(Y[q_], E.shapes(Y[q_]), i, E.cell, E.half, E.col, pt, jj, vv)
                    full = np.zeros(len(p)+1, np.int64); full[1:][g] = np.diff(pt); full = np.cumsum(full); q = pt[-1]; parts.append(sp.csr_matrix((vv[:q].copy(), jj[:q].copy(), full), (len(p), E.n)))
                Cs.append(sp.vstack(parts))
            C = sp.hstack(Cs).tocsr(); be += C.T@be_; bw += C.T@bw_; z = 20000
            for s in range(0, C.shape[0], z): N += (C[s:s+z].T@(near[s:s+z]@C)).toarray()
        E = type('', (), dict(n=nE))
        dg = np.sqrt(np.maximum(np.diag(N), 1e-300)); M = N/dg[:, None]/dg; M = (M+M.T)/2; M[np.diag_indices(E.n)] += 1e-8; F = sl.cho_factor(M); xe, xw = sl.cho_solve(F, be/dg), sl.cho_solve(F, bw/dg); r = dict(functions=E.n, force_before=tot, force_after=tot-float((be/dg)@xw), e_left=1-float((be/dg)@xe)/ee, w_left=1-float((bw/dg)@xw)/ww); out[kd] = r
        print('CURE %s %s functions %d: force error %.3f %% before, %.3f %% after | energy of the miss left %.2f, of the push alone %.2f' % (name, kd, E.n, 100*tot/exact, 100*r['force_after']/exact, r['e_left'], r['w_left']), round(time.time()-t0), 's', flush=True)
    return out
