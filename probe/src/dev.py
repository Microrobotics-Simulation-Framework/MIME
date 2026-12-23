"""An exact change of basis, same span. Every OLD node of a refined region gets a level-k function too:
   psi^k_i = (the node's level-(k-1) function) - sum over the NEW level-k nodes j of c_ij * (w_k phi^k_j),
   c_ij = phi^(k-1)_i(x_j) * rho(x_j), the Q2 interpolation stencil (fixed pattern) times rho = w_(k-1) / w_k at the node (ratio = 1) or times 1 (ratio = 0).
The cycle runs on the generating system D G, G = [I | the psi columns]: level-wise cell + star patches over ALL nodes of a level, 81 unknowns each,
and its result is mapped back by G. Nothing in the space or the answer changes: M = G M_gen G'."""
import numpy as np, scipy.sparse as sp, time
V1 = {-3: -1 / 8, -1: 3 / 8, 0: 1., 1: 3 / 8, 3: -1 / 8}; M1 = {-1: 3 / 4, 0: 1., 1: 3 / 4}          # level-(k-1) vertex / mid node function at the level-k nodes, one axis

def Phi(S, X, mode):
    if mode == 2: return np.zeros(len(X))
    a = np.maximum(np.linalg.norm(X - S.C[0], axis=1) - S.R[0], 1e-15); b = np.maximum(S.R[1] - np.linalg.norm(X - S.C[1], axis=1), 1e-15)
    return 1 / a + (0 if mode == 3 else 1 / b)

def rho(S, X, mode, hk, hp):
    """ratio = 2: rho = w_(k-1) / w_k continued through the wall with the SIGNED distance (1 / Phi = a b / (a + b)); a diagnostic variant"""
    a = np.linalg.norm(X - S.C[0], axis=1) - S.R[0]; b = S.R[1] - np.linalg.norm(X - S.C[1], axis=1); q = a if mode == 3 else a * b / (a + b); q = np.maximum(q, -.9 * hp)
    return (q + hk) / (q + hp)

def build_G(S, mode=0, ratio=1, closed=0):
    """G (nu x n_gen, csc), inv_gen (the padded node arrays of all levels -> generating column), number of psi columns a level"""
    nu = S.nu; G = sp.identity(nu, format='csc'); inv = S.inv.copy(); ncol = nu; added = []
    for k in range(1, S.L + 1):
        n = S.n[k]; p = np.argwhere(np.ones((n + 1,) * 3, bool)) if closed else np.argwhere(np.ones((n - 1,) * 3, bool)) + 1; nn = 2 * p   # closed = 1: also the old nodes ON the region's surface
                           # old nodes strictly inside region k (level-k half-cell index from the region's origin)
        if closed == 2: p = p[((p == 0) | (p == n)).any(1)]; nn = 2 * p                              # only the old nodes ON the surface (the rig was built with all inner nodes)
        a = S.o[k] + p - 2 * S.o[k-1]                                                              # the same node, level-(k-1) index from region k-1's origin
        ok = ((a >= 0) & (a <= 2 * S.n[k-1])).all(1); nn, a = nn[ok], a[ok]
        par3 = S.sz[k-1] + 3 * np.ravel_multi_index(tuple(a[:, d] + 1 for d in range(3)), S.sh[k-1])  # the parent's slot: an HB column, or a psi column made one level up
        rows, cols, vals, pc, slot = [], [], [], [], []
        for c in range(3):
            par = inv[par3 + c]; live = par >= 0
            for q in np.flatnonzero(live):
                st = [V1 if a[q, d] % 2 == 0 else M1 for d in range(3)]
                s = np.array([[sx, sy, sz_] for sx in st[0] for sy in st[1] for sz_ in st[2] if (sx, sy, sz_) != (0, 0, 0)]); w = np.array([st[0][x] * st[1][y] * st[2][z] for x, y, z in s])
                b = nn[q] + s; o = ((b > 0) & (b < 2 * n)).all(1); b, w = b[o], w[o]
                j = inv[S.sz[k] + 3 * np.ravel_multi_index(tuple(b[:, d] + 1 for d in range(3)), S.sh[k]) + c]; o = j >= 0; b, w, j = b[o], w[o], j[o]
                if ratio == 2 and len(j): w = w * rho(S, S.org + S.h0 / 2**k * (S.o[k] + b / 2), mode, S.lk[k], S.lk[k-1])
                if ratio == 1 and len(j):
                    ph = Phi(S, S.org + S.h0 / 2**k * (S.o[k] + b / 2), mode); w = w * (1 + S.lk[k] * ph) / (1 + S.lk[k-1] * ph)
                rows.append(j); cols.append(np.full(len(j), len(pc))); vals.append(-w); pc.append(par[q]); slot.append(S.sz[k] + 3 * np.ravel_multi_index(tuple(nn[q] + 1), S.sh[k]) + c)
        if not pc: added.append(0); continue
        E = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (nu, len(pc))); New = (G[:, np.array(pc)] + E).tocsc()
        G = sp.hstack([G, New]).tocsc(); inv[np.array(slot)] = ncol + np.arange(len(pc)); ncol += len(pc); added.append(len(pc))
    return G, inv, added

class Gen:
    """S.setup on the generating system; cycle(b) = G M_gen G' b. drop: psi columns with no entry in D are left out (a function that is exactly zero in the fluid)."""
    def __init__(s, S, kind='cell+star', mode=0, ratio=1, extra=None, closed=0, guard=0, extra_fn=None):
        t = time.time(); G, inv, s.added = build_G(S, mode, ratio, closed); Dg = (S.Dh @ G).tocsc(); Dg.sort_indices(); nz = np.diff(Dg.indptr) > 0
        if guard:                                                                                   # diagnostic only (one-weight arm): a psi that is zero up to rounding is left out
            nrm = np.asarray(Dg.multiply(Dg).sum(0)).ravel(); nz &= nrm > guard * nrm.max()
        if not nz.all():                                                                            # exactly zero functions (no fluid part at all): no unknown, as the rig does for the HB columns
            keep = np.flatnonzero(nz); new = np.full(Dg.shape[1], -1, np.int64); new[keep] = np.arange(len(keep)); Dg = Dg[:, keep]; G = G[:, keep]; inv = np.where(inv >= 0, new[np.maximum(inv, 0)], -1)
        s.G, s.Gt, s.ngen, s.nzero = G.tocsr(), G.T.tocsr(), Dg.shape[1], int((~nz).sum())
        nrm = np.sqrt(np.asarray(Dg.multiply(Dg).sum(0)).ravel()); s.psi_norm = nrm[S.nu:]; s.S = S
        old = S.Dh, S.Dht, S.nu, S.inv
        if extra_fn: extra = extra_fn(S, inv)
        try: S.Dh, S.Dht, S.nu, S.inv = Dg, Dg.T, Dg.shape[1], inv; S.setup(kind, extra=extra)
        finally: S.Dh, S.Dht, S.nu, S.inv = old
        s.inv = inv; s.t = time.time() - t
    def cycle(s, b): return s.G @ s.S.cycle(s.Gt @ b)

def face_patches(S, inv):
    """One patch a level-(k-1) face on the surface of region k: the level-k nodes of the closed 1 x 2 x 2 block of level-k cells behind it (75 node slots,
    at most 59 with a function: the psi of the 9 old nodes on the face and the 50 nodes behind). Fixed shape."""
    out = {}
    for k in range(1, S.L + 1):
        n = S.n[k]; m = n // 2; pl = []; g = np.argwhere(np.ones((3, 5, 5), bool))
        for ax in range(3):
            for side in (0, 1):
                for c in np.argwhere(np.ones((m, m), bool)):
                    nn = np.empty((75, 3), np.int64); o = [d for d in range(3) if d != ax]
                    nn[:, ax] = g[:, 0] if side == 0 else 2 * n - g[:, 0]; nn[:, o[0]] = 4 * c[0] + g[:, 1]; nn[:, o[1]] = 4 * c[1] + g[:, 2]
                    q = inv[(S.sz[k] + 3 * np.ravel_multi_index(tuple(nn[:, d] + 1 for d in range(3)), S.sh[k]))[:, None] + np.arange(3)].ravel(); q = q[q >= 0]
                    if len(q): pl.append(q.astype(np.int64))
        out[k] = pl
    return out
