"""Count of dependent stages, independent items and numbers touched in one step."""
import numpy as np


def colour(patches, ncell):
    """greedy colours in the given order; two patches conflict if they share a cell. Also the depth of the given order."""
    used = [set() for _ in range(ncell)]
    last = np.zeros(ncell, int)
    col, depth = [], 0
    for _, _, parts in patches:
        cs = [c for c, _, _ in parts]
        u = set().union(*(used[c] for c in cs))
        k = 0
        while k in u:
            k += 1
        for c in cs:
            used[c].add(k)
        col.append(k)
        d = 1 + max(last[c] for c in cs)
        for c in cs:
            last[c] = d
        depth = max(depth, d)
    return np.array(col), depth


def count(sv, im=None):
    """im: count the sweeps on energy images instead. stages: (name, independent blocks, independent output numbers, numbers touched)."""
    st, info = [], []

    def add(name, blocks, outs, numbers):
        st.append((name, int(blocks), int(outs), int(numbers)))
    nz = lambda M: M.nnz
    for i, l in enumerate(sv.lv):
        nD = sum(d.size for d in l.D)
        if i == 0:
            add('loop: residual', len(l.D), l.n, 2 * nD + 2 * nz(l.G))
            add('loop: image of the correction', len(l.D), l.off[-1], nD)
            add('loop: products and updates of vectors', l.n, l.n, 6 * l.n)
        if i == len(sv.lv) - 1:
            Y = sv.patch[i][0][1]
            add('last level', 1, Y.shape[0], 2 * Y.size)
            add('tree: last level, transposed', 1, sv.T0.shape[1], sv.T0.size)
            add('tree: last level', 1, sv.T0.shape[0], sv.T0.size)
            break
        pt = sv.patch[i]
        col, depth = colour(pt, len(l.cells))
        nc = col.max() + 1
        cnt = np.bincount(col)
        info.append(dict(K=l.K, patches=len(pt), colours=int(nc), depth_given_order=int(depth), a_colour_max=int(cnt.max()),
                         a_colour_median=float(np.median(cnt)), a_colour_least=int(cnt.min()), biggest=max(len(p[0]) for p in pt),
                         numbers=int(sum(p[1].size for p in pt))))
        for c in range(nc):
            q = [pt[j] for j in np.nonzero(col == c)[0]]
            w = sum(4 * w_.size for j in np.nonzero(col == c)[0] for _, w_ in im.W[i][j]) if im else sum(2 * p[1].size + 2 * sum(sv.lv[i].D[a].shape[0] * len(b) for a, b, _ in p[2]) for p in q)
            o = min(sum(p[1].shape[1] for p in q), sum(len(p[0]) for p in q))
            add('sweep %d' % i, len(q), o, w)
            add('sweep %d' % i, len(q), o, w)
        nY = sum(p[1].size for p in pt)
        if im:
            add('kernels %d: in' % i, len(pt), sum(p[1].shape[1] for p in pt), nY)
            add('kernels %d: out' % i, len(pt), l.n, nY)
            nD = sum(q.size for _, q in im.q[i] if q is not None)
        m = np.diff(sv.R[i].indptr)
        merged = int((m > 1).sum())
        add('transfer %d: down' % i, len(l.D), sv.P[i].shape[1], nD + nz(sv.P[i]))
        add('transfer %d: up' % i, len(l.D), l.n, nD + nz(sv.P[i]))
        add('tree %d: down' % i, merged, sv.P[i].shape[1], nz(sv.Tt[i]) + nz(sv.P[i]))
        add('tree %d: up' % i, merged, l.G.shape[0], nz(sv.Tt[i]) + nz(sv.R[i]) + nz(l.G))
    tot = sum(s[3] for s in st)
    big = lambda k, lim: sum(s[3] for s in st if s[k] > lim) / tot
    by = {}
    for s in st:
        g = s[0].split(' ')[0].split(':')[0]
        by[g] = by.get(g, 0) + s[3]
    return dict(levels=info, stages=len(st), numbers=tot, share_blocks_over_1000=big(1, 1000), share_blocks_over_100=big(1, 100), share_blocks_over_30=big(1, 30),
                share_outputs_over_1000=big(2, 1000), share_outputs_over_100=big(2, 100), by={k: v / tot for k, v in by.items()},
                stage_kinds={g: sum(s[0].split(' ')[0].split(':')[0] == g for s in st) for g in by}, list=st)


def bytes_of(sv):
    """bytes of numbers kept, by part: 'distinct' leaves out a cell's root repeated unchanged on a coarser level."""
    seen, dist, leaf = set(), 0, sum(d.size for d in sv.lv[0].D)
    for l in sv.lv:
        for c, d in zip(l.cells, l.D):
            if c not in seen:
                dist += d.size
            seen.add(c)
    # a merged cell has an index of its own (a coarser level), so equal indices mean an equal cell
    a = dict(leaf_roots=leaf, roots=sum(d.size for l in sv.lv for d in l.D), roots_distinct=dist, kernels=sum(Y.size for p in sv.patch for _, Y, _ in p),
             transfers=sum(P.nnz for P in sv.P), tree=sum(T.nnz for T in sv.Tt) + sv.T0.size, rows_leaf=sv.lv[0].G.nnz, rows_coarse=sum(l.G.nnz for l in sv.lv[1:]))
    return a
