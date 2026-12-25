"""gates.py OUT CODE:CASE ...: four read-only gates on the discrete problem of a code. Numbers only."""
import json, resource, sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
import two
nr = np.linalg.norm


def g0(s, raw, least):
    I = np.concatenate([np.repeat(c, len(c)) for c in s.cols])
    J = np.concatenate([np.tile(c, len(c)) for c in s.cols])
    asm = lambda K: sp.csr_matrix((np.concatenate([k.ravel() for k in K]), (I, J)), (s.n, s.n))
    sq = asm([r.T @ r for r in s.R])
    A = asm(raw)
    A.sort_indices(), sq.sort_indices()
    big = abs(A).max()
    d = A.diagonal()
    E = (A - sq).tocoo()
    q = np.sqrt(d)
    rel = np.abs(E.data) / (q[E.row] * q[E.col])
    leaf = [np.abs(k - r.T @ r).max() / k.max() for k, r in zip(raw, s.R)]
    o = dict(entries=int(A.nnz), over_largest=float(np.abs(E.data).max() / big), over_own_diagonals=float(rel.max()), worst_leaf=float(max(leaf)), least_weight=float(least), least_diag_over_largest=float(d.min() / d.max()),
             asym=float(abs(A - A.T).max() / big))
    # control: a term that is not a leaf square, on an unknown of a leaf (first unknown of the list) and one of another leaf, 1e-11 of the largest entry: seen over the 1e-12 line?
    g = np.random.default_rng(5)
    seen = 0
    D = (A - sq).tocsr()
    for _ in range(100):
        i, j = g.integers(s.n, size=2)
        seen += abs(D[i, j] + 1e-11 * big) / big > 1e-12
    o['planted_seen'] = [int(seen), 100]
    return o


def leaf_kernel(s, c, root):
    """rows of the leaf in unit-energy unknowns, unit length; kernel by count; energy values on it"""
    R = s.R[c]
    z = nr(R, axis=0)
    z = 1 / np.where(z > 0, z, 1)
    B = s.B[[4 * c + t for t in range(4) if not (t == 0 and c == root)]][:, s.cols[c]].toarray() * z
    B = B / nr(B, axis=1)[:, None]
    _, sv, Vt = np.linalg.svd(B)
    Z = Vt[len(B):].T
    return z, sv, Z, np.linalg.svd(R * z, compute_uv=False), np.linalg.svd((R * z) @ Z, compute_uv=False)


def main(out, jobs):
    res = []
    for j in jobs:
        t0 = time.time()
        code, name = j.split('=')
        s = getattr(two, 'code_' + code)(name)
        rec = dict(code=code, case=name, leaves=s.N, unknowns=s.n, levels=np.bincount([k for k, _ in s.leaf]).tolist(), cut=int(s.cut.sum()), least_share=float(s.share.min()), both_walls=int(s.both.sum()), motions=int(s.F.shape[1]))
        print(j, rec, round(time.time() - t0), flush=True)
        rec['G0'] = g0(s, *getattr(two, 'raw_' + code)(s))
        # G2: flux rows
        one = s.one[::4]
        N = sp.diags(one) @ s.B[::4]
        cs, cm = np.abs(np.asarray(N.sum(0)).ravel()), abs(N).max(0).toarray().ravel()
        big = cm.max()
        ok = cm > 0
        nreg, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(s.links)), s.links.T), (s.N, s.N)), directed=False)
        U = sp.diags(1 / np.sqrt(np.asarray(s.B.multiply(s.B).sum(1)).ravel())) @ s.B
        M = (U[::4] @ U[::4].T).toarray()
        ev = np.linalg.eigvalsh(M)
        root = int(np.argmax(one**2))                                  # one = share of volume: the leaf with the largest piece
        keep = np.setdiff1d(np.arange(4 * s.N), [4 * root])
        Uk = U[keep].tocsr()
        W = (Uk @ Uk.T).tocsc()
        lu = spl.splu(W, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True))
        x = np.random.default_rng(1).standard_normal(len(keep))
        for _ in range(60):
            x = lu.solve(x / nr(x))
        x = x / nr(x)
        rec['G2'] = dict(regions=int(nreg), region_sizes=np.sort(np.bincount(lab))[::-1][:5].tolist(), sum_over_largest_entry=float(cs.max() / big), sum_over_own_entry=float((cs[ok] / cm[ok]).max()), flux_gram_least=[float(v) for v in ev[:4]],
                         flux_rows_zero=int((np.asarray(abs(s.B[::4]).sum(1)).ravel() == 0).sum()), row_gram_least=float(x @ (W @ x)), row_gram_fill=float(lu.L.nnz / ((W.nnz + len(keep)) / 2)), row_gram_factor=int(lu.L.nnz),
                         data_net_over_size=[float(v) for v in np.abs(s.one @ s.Graw) / nr(s.Graw, axis=0)], data_net_over_flux_sum=[float(v) for v in np.abs(one @ s.Graw[::4]) / (np.abs(one[:, None] * s.Graw[::4]).sum(0))], root_share=float(s.share[root]), root_one=float(one[root]),
                         net_after_projection=[float(v) for v in np.abs(s.one @ s.G) / nr(s.G, axis=0)])
        # G1, G3: leaves
        T = []
        for c in range(s.N):
            z, sv, Z, full, kr = leaf_kernel(s, c, root)
            m = len(s.cols[c])
            T.append([m, int((full > 1e-13 * full[0]).sum()), full[min(len(full), m) - 1] / full[0] if len(full) >= m else 0., sv[-1] / sv[0], Z.shape[1], int((kr < 1e-2 * kr[0]).sum()), int((kr < 1e-4 * kr[0]).sum())] + [kr[-q] / kr[0] if len(kr) >= q else np.nan for q in (1, 3, 4, 6, 7, 9, 10, 12, 13)])
        T = np.array(T)
        lv = np.array([k for k, _ in s.leaf])
        cls = dict(uncut=~s.cut & (s.jump == 0) & ~s.coarse, uncut_face_jump=~s.cut & (s.jump == 1), uncut_edge_jump=~s.cut & (s.jump == 2), uncut_corner_jump=~s.cut & (s.jump == 3), uncut_coarse_side=~s.cut & s.coarse,
                   cut_one_wall=s.cut & ~s.both & (s.share > 1e-3), cut_jump=s.cut & (s.jump > 0), film=s.both, sliver=s.share <= 1e-3, tip=s.share <= 1e-8)
        G1, G3 = {}, {}
        for k, q in cls.items():
            if q.any():
                t = T[q]
                G1[k] = dict(leaves=int(q.sum()), longest=int(t[:, 0].max()), short_rank=int((t[:, 1] < t[:, 0]).sum()), least_energy_value=float(t[:, 2].min()), least_row_value=float(t[:, 3].min()))
                G3[k] = dict(leaves=int(q.sum()), under_1e2=np.bincount(t[:, 5].astype(int)).tolist(), under_1e4_most=int(t[:, 6].max()), median=dict(zip(('s1', 's3', 's4', 's6', 's7', 's9', 's10', 's12', 's13'), [float('%.2g' % v) for v in np.nanmedian(t[:, 7:], axis=0)])),
                             least=dict(zip(('s1', 's3', 's4', 's6', 's7', 's9', 's10', 's12', 's13'), [float('%.2g' % v) for v in np.nanmin(t[:, 7:], axis=0)])))
        ct = np.zeros(s.n)
        for c in s.cols:
            ct[c] += 1
        rec['G1'] = dict(rows_outside_energy_list=int(s.dead), longest=int(T[:, 0].max()), short_rank=int((T[:, 1] < T[:, 0]).sum()), holders_most=int(ct.max()), held_by_one=int((ct == 1).sum()), by=G1)
        rec['G3'] = dict(over6=int((T[:, 5] > 6).sum()), over8=int((T[:, 5] > 8).sum()), over12=int((T[:, 5] > 12).sum()), most=int(T[:, 5].max()), by=G3)
        rec['seconds'], rec['peak_gib'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(json.dumps({k: rec[k] for k in ('G0', 'G2')}), rec['G1']['longest'], rec['G1']['short_rank'], rec['G3']['most'], round(rec['seconds']), rec['peak_gib'], flush=True)
        res.append(rec)
        json.dump(res, open(out, 'w'), indent=1, default=lambda v: v.item())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
