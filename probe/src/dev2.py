"""Mine (S3D), beside S3C's dev.py. outside_patches: one patch a level-(k-1) cell that touches region k from OUTSIDE (face, edge or corner): its 27 nodes, where a node
ON region k's surface is taken with its one-sided function psi (the generating column in the level-k slot) and the others with their level-(k-1) function.
That is the cell patch of the leaf mesh's own (hanging-node) basis, which S3C's cycle lacks. At most 81 unknowns, fixed shape, no threshold.
gen(S, S2, outside): dev.Gen2 with the face patches, and these if asked. ratios: |psi| / |its parent| for every psi (column norms)."""
import numpy as np, dev, fc
O3 = fc.O3
def outside_patches(S, inv):
    out = {}
    for k in range(1, S.L + 1):
        m = S.n[k] // 2; lo = S.o[k] // 2 - S.o[k-1]; pl = []
        for c in np.argwhere(np.ones((m + 2,) * 3, bool)) - 1 + lo:
            if ((c >= lo) & (c < lo + m)).all() or not ((c >= 0) & (c < S.n[k-1])).all(): continue
            a = 2 * c + O3; p = a - 2 * lo; on = ((p >= 0) & (p <= S.n[k])).all(1); q = []
            fk = S.sz[k] + 3 * np.ravel_multi_index(tuple(np.clip(2 * p[:, d], 0, 2 * S.n[k]) + 1 for d in range(3)), S.sh[k]); fp = S.sz[k-1] + 3 * np.ravel_multi_index(tuple(a[:, d] + 1 for d in range(3)), S.sh[k-1])
            for comp in range(3): q.append(np.where(on, inv[fk + comp], inv[fp + comp]))
            q = np.unique(np.concatenate(q)); q = q[q >= 0]
            if len(q): pl.append(q.astype(np.int64))
        out[k] = pl
    return out
O5 = fc.O5
def block_patches(S, inv, minfaces=1):
    """One patch a coarse cell in the OUTERMOST layer of region k that touches at least `minfaces` faces of its true surface (1: every such cell; 2: the cells along the
    region's edges and corners): the level-k slots of its closed 2 x 2 x 2 block of level-k cells (125 nodes, psi on the surface), at most 375 unknowns. Fixed shape."""
    out = {}
    for k in range(1, S.L + 1):
        n = S.n[k]; m = n // 2; pl = []; tlo = S.o[k] != 0; thi = S.o[k] + n != S.n[0] * 2**k
        for c in np.argwhere(np.ones((m,) * 3, bool)):
            if (((c == 0) & tlo) | ((c == m - 1) & thi)).sum() < minfaces: continue
            nn = 4 * c + O5; q = inv[(S.sz[k] + 3 * np.ravel_multi_index(tuple(nn[:, d] + 1 for d in range(3)), S.sh[k]))[:, None] + np.arange(3)].ravel(); q = q[q >= 0]
            if len(q): pl.append(q.astype(np.int64))
        out[k] = pl
    return out
def gen(S, S2, outside=0, faces=1, block=0):
    old = dev.face_patches
    def both(S_, inv):
        f = old(S_, inv) if faces else {k: [] for k in range(1, S_.L + 1)}
        if outside:
            o = outside_patches(S_, inv)
            for k in o: f[k] = f.get(k, []) + o[k]
        if block:
            o = block_patches(S_, inv, block)
            for k in o: f[k] = f.get(k, []) + o[k]
        return f
    dev.face_patches = both
    try: Gn = dev.Gen2(S, S2, 'cell+star', 1)
    finally: dev.face_patches = old
    return Gn
def ratios(S, Gn):
    cn = np.sqrt(np.asarray(Gn.Dg.multiply(Gn.Dg).sum(0)).ravel()); G = Gn.G.tocsc(); r = []
    for j in range(S.nu, Gn.ngen):
        i = G.indices[G.indptr[j]:G.indptr[j+1]]; v = G.data[G.indptr[j]:G.indptr[j+1]]; par = i[np.argmax(v)]; r.append(cn[j] / cn[par])
    return np.array(r)

import scipy.sparse as sp, time
class Gen3:
    """S3C's dev.Gen2 (copied, same psi columns) with: the load of every psi assembled directly (rigs from fd.py); the generating system kept for an outer solve in
    generating coordinates (Dg, Bg, fg, drag, rhs); outside = 1: the outside cell patches; swap = 1: the parent of a psi is replaced by the psi in the generating
    system (its column, its load, its slots on both levels), so the system has the rig's size again and no parent / psi pair."""
    def __init__(s, S, S2, kind='cell+star', faces=1, outside=0, swap=0, block=0, scale=0):
        t = time.time(); meta = []; G, inv, s.added = dev.build_G(S, 0, 0, closed=2, meta=meta); e = S2.inv[S.act]; assert (e >= 0).all(); G = G.tocsc()
        D2 = S2.Dh.tocsc(); blocks = [D2[:, e]]; lv2 = np.array([K for K, x in S2.leaf]); ro = D2.shape[0] - S2.nrow; fg = [S2.f[e]]; par = []
        for k in range(1, S.L + 1):
            m = meta[k-1]; nc = len(m['pc']); n = S.n[k]
            if nc == 0: continue
            assert (m['pc'] < S.nu).all(), 'a psi whose parent is a psi (coincident surfaces): not handled'
            out = np.zeros(D2.shape[0])
            for q in np.flatnonzero(lv2 < k): out[S2.rowof[q][0]:S2.rowof[q][1]] = 1; out[ro + 4 * q:ro + 4 * q + 4] = 1
            Par = sp.diags(out) @ sp.hstack(blocks).tocsc()[:, m['pc']]; rows, cols, vals = [], [], []
            node = (m['slot'] - S.sz[k]) // 3; comp = (m['slot'] - S.sz[k]) % 3; nn = np.array(np.unravel_index(node, S.sh[k])).T - 1; a = (S.o[k] + nn // 2 - 2 * S.o[k-1])
            for q in range(nc):
                st = [dev.V1 if a[q, d] % 2 == 0 else dev.M1 for d in range(3)]
                sh_ = np.array([[x, y, z] for x in st[0] for y in st[1] for z in st[2]]); w = np.array([st[0][x] * st[1][y] * st[2][z] for x, y, z in sh_])
                b = nn[q] + sh_; o = ((b >= 0) & (b <= 2 * n)).all(1) & ((b == 0) | (b == 2 * n)).any(1); b, w = b[o], w[o]
                sl = S.sz[k] + 3 * np.ravel_multi_index(tuple(b[:, d] + 1 for d in range(3)), S.sh[k]) + comp[q]; j = S2.inv[sl]; o = (j >= 0) & (S.inv[sl] < 0)
                rows.append(j[o]); cols.append(np.full(o.sum(), q)); vals.append(w[o])
            C = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (S2.nu, nc)); Psi = (Par + D2 @ C).tocsc(); Psi.eliminate_zeros(); blocks.append(Psi)
            fout = sum(S2.fK[K] for K in S2.fK if K < k); fg.append(fout[e[m['pc']]] + C.T @ S2.f); par.append(m['pc'])
        Dg = sp.hstack(blocks).tocsc(); Dg.sort_indices(); fg = np.concatenate(fg); par = np.concatenate(par) if par else np.zeros(0, np.int64); nz = np.diff(Dg.indptr) > 0; s.nzero = int((~nz).sum())
        cn = np.sqrt(np.asarray(Dg.multiply(Dg).sum(0)).ravel()); s.ratio = cn[S.nu:][nz[S.nu:]] / cn[par[nz[S.nu:]]]                                      # |psi| / |parent|
        s.fcheck = float(np.abs(fg - G.T @ S.f)[: S.nu].max() / np.abs(S.f).max())                                                                       # the rig's own columns: the two rigs' loads agree
        src = np.arange(Dg.shape[1])
        if swap:
            j = S.nu + np.flatnonzero(nz[S.nu:]); src = np.arange(S.nu); src[par[j - S.nu]] = j; new = np.full(Dg.shape[1], -1, np.int64); new[:S.nu] = np.arange(S.nu); new[j] = par[j - S.nu]
        else:
            src = np.flatnonzero(nz); new = np.full(Dg.shape[1], -1, np.int64); new[src] = np.arange(len(src))
        Dg = Dg[:, src]; G = G[:, src]; fg = fg[src]; inv = np.where(inv >= 0, new[np.maximum(inv, 0)], -1)
        if scale:                                                                                               # every column to unit norm: the same span, the same patches
            sd = sp.diags(1 / np.sqrt(np.asarray(Dg.multiply(Dg).sum(0)).ravel())); Dg = (Dg @ sd).tocsc(); Dg.sort_indices(); G = (G @ sd).tocsc(); fg = sd @ fg
        s.src = src
        s.S, s.Dg, s.Dgt, s.G, s.inv, s.fg, s.ngen, s.r = S, Dg, Dg.T.tocsr(), G.tocsr(), inv, fg, Dg.shape[1], S.r
        s.Bg = (Dg[ro:, :] / np.sqrt(S.r)).tocsr(); s.Bgt = s.Bg.T.tocsr(); s.diag = np.asarray(Dg.multiply(Dg).sum(0)).ravel()
        old = S.Dh, S.Dht, S.nu, S.inv; ex = dev.face_patches(S, inv) if faces else {k: [] for k in range(1, S.L + 1)}
        if outside:
            o = outside_patches(S, inv)
            for k in o: ex[k] = ex.get(k, []) + o[k]
        if block:
            o = block_patches(S, inv, block)
            for k in o: ex[k] = ex.get(k, []) + o[k]
        try: S.Dh, S.Dht, S.nu, S.inv = Dg, Dg.T, Dg.shape[1], inv; S.setup(kind, extra=ex)
        finally: S.Dh, S.Dht, S.nu, S.inv = old
        s.SS, s.PP, s.npatch = S.S, S.P, S.npatch; s.t = time.time() - t
    def cyc(s, b): s.S.S, s.S.P = s.SS, s.PP; return s.S.cycle(b)
    def H(s, y): return s.Dgt @ (s.Dg @ y)
    def A(s, x): return [s.H(x[0]) + s.Bgt @ s.S.proj(x[1]), s.S.proj(s.Bg @ x[0])]
    def rhs(s): return [s.fg + s.r * (s.Bgt @ s.S.ge), s.S.ge]
    def drag(s, y): Dy = s.Dg @ y; By = s.Bg @ y; return float(s.S.e0 - 2 * s.fg @ y + Dy @ Dy - s.r * By @ By)
