"""least row value of patches (the leaves round a vertex) and aligned 2 x 2 merges, and the condition of the unit-diagonal K.
args: seed count forms out : births of random paths, the wall moved to offset d past (and before) the vertex;
      'tip': a wedge body whose tip reaches a face's end region leaving a wet sliver of length s between two large pieces"""
import sys, json, numpy as np
from bf import *
from audit import BOD, events
from mot import setup, births

Q = Quad(8)


def scaled_rows(S):
    p = S.p; M = S.M; d = S.K.diagonal(); B = S.B.tocsr(); out = {}
    for n in np.where(p.wet)[0]:
        R = B[3 * n:3 * n + 3].toarray(); R[:, ~S.ok] = 0
        cols = np.where(np.abs(R).sum(0) > 0)[0]; R = R[:, cols]
        own = np.zeros(len(cols), bool)
        C = p.own.get(n)
        if C is not None and len(C['ids']):
            ow = np.concatenate([2 * C['ids'], 2 * C['ids'] + 1]); own = np.isin(cols, ow)
        met = R[:, ~own] / np.sqrt(d[cols[~own]])
        A = met @ met.T
        if own.any():
            Ko = S.K[cols[own]][:, cols[own]].toarray(); t = 1 / np.sqrt(np.diag(Ko)); Ro = R[:, own] * t
            A = A + Ro @ np.linalg.solve(Ko * t[:, None] * t, Ro.T)
        L = np.linalg.cholesky(A)
        out[n] = (cols, np.linalg.solve(L, R), L[0, 0])            # last: 1 / M_00, the closing sums' weight
    return out


def patches(S, only=None):
    """least row value over patches; only = restrict to patches holding leaf 'only'"""
    p = S.p; M = S.M; SR = scaled_rows(S); d = S.K.diagonal()
    users = {}
    for n in np.where(p.wet)[0]:
        for i in p.gather(n)[1]:
            users.setdefault(int(i), set()).add(int(n))
    vert = {}
    for n in np.where(p.wet)[0]:
        X, Y = M.i0[n]; m = 2 * int(M.m[n])
        for a in (0, m):
            for b in (0, m):
                vert.setdefault((int(X) + a, int(Y) + b), set()).add(int(n))
    # a hanging vertex lies on the coarse leaf's edge: add that leaf
    for f, (o, pos, st, L, cm, cp, hang) in enumerate(M.faces):
        if hang and p.fd[f] is not None:
            e = int(round(L / M.q))
            for v in (st, st + e):
                key = (pos, v) if o == 'v' else (v, pos)
                vert.setdefault(key, set()).update((cm, cp))
    sets = {('v',) + k: v for k, v in vert.items() if len(v) > 1}
    for n in np.where(p.wet)[0]:
        k, i, j = M.leaves[n]
        sets.setdefault(('m', k, i >> 1, j >> 1), set()).add(int(n))
    adj = {}
    for f, (o, pos, st, L, cm, cp, hang) in enumerate(M.faces):
        if p.fd[f] is not None:
            adj.setdefault(cm, set()).add(cp); adj.setdefault(cp, set()).add(cm)
    best = (np.inf, None); patches.nz, patches.zero = np.inf, 0
    for key, cs in sets.items():
        if len(cs) < 2 or (only is not None and only not in cs) or all(p.far[c] for c in cs):
            continue
        cl = sorted(cs)
        fn = {i for c in cl for i in p.gather(c)[1] if users[int(i)] <= cs}
        cols = np.array(sorted([2 * i + c for i in fn for c in (0, 1) if S.ok[2 * i + c] and d[2 * i + c] > 0]), int)
        R = np.zeros((3 * len(cl), len(cols))); pos = {c: k for k, c in enumerate(cols)}
        for a, c in enumerate(cl):
            cc, Rr, m0 = SR[c]
            for q, x in enumerate(cc):
                if x in pos: R[3 * a:3 * a + 3, pos[x]] = Rr[:, q]
        t = 1 / np.sqrt(d[cols]); Kc = S.K[cols][:, cols].toarray() * t[:, None] * t; R = R * t
        # closing sums of the joined sets
        rest, T = set(cl), []
        while rest:
            st = [rest.pop()]; comp = set(st)
            while st:
                for b in adj.get(st.pop(), ()):
                    if b in rest: rest.remove(b); comp.add(b); st.append(b)
            v = np.zeros(3 * len(cl))
            for c in comp: v[3 * cl.index(c)] = SR[c][2]
            T.append(v / np.linalg.norm(v))
        T = np.array(T).T; Cq = np.linalg.svd(T.T)[2][T.shape[1]:]
        if len(cols):
            ew, ev = np.linalg.eigh(Kc); g = ew > 1e-14 * ew[-1]
            G = Cq @ (R @ (ev[:, g] / np.sqrt(ew[g])))
        else:
            G = np.zeros((len(Cq), 1))
        sv = np.linalg.svd(G, compute_uv=False); v = sv[-1] if G.shape[1] >= G.shape[0] else 0.0
        if v < 1e-12:
            patches.zero += 1
        elif v < patches.nz:
            patches.nz = float(v)
        if v < best[0]:
            best = (float(v), key)
    return best


def cond(S):
    d = S.K.diagonal(); k = np.where(S.ok & (d > 0))[0]
    A = (sp.diags(1 / np.sqrt(d[k])) @ S.K[k][:, k] @ sp.diags(1 / np.sqrt(d[k]))).toarray()
    e = np.linalg.eigvalsh(A); return float(e[-1] / e[0])


if __name__ == '__main__':
    mode = sys.argv[1]; forms = sys.argv[4].split(','); out = sys.argv[5]; R = []
    if mode == 'birth':
        for seed in range(int(sys.argv[2]), int(sys.argv[2]) + int(sys.argv[3])):
            me, body, c0, dr = setup(seed, 'square')
            for s, g, born, hang in births(me, body, c0, dr)[:3]:
                r = dict(seed=seed, s=s, hang=bool(hang), born=born)
                for f in forms:
                    for x in (1e-2, 1e-3, 1e-4, 1e-6, -1e-4):
                        S = Sys(Pose(me, [polybody(c0 + (s + x) * dr, *body)], 1.0, f), Q, {})
                        r['%s_%g' % (f, x)] = patches(S)[0]
                        r['%s_%g_nz' % (f, x)] = (patches.nz, patches.zero)
                        if x > 0: r['%s_%g_born' % (f, x)] = patches(S, born[0])[0]; r['%s_%g_bornnz' % (f, x)] = (patches.nz, patches.zero)
                        if x in (1e-2, 1e-6): r['%s_%g_cond' % (f, x)] = cond(S)
                R.append(r); json.dump(R, open(out, 'w')); print(r, flush=True)
    else:
        me = Mesh(18, 14, [(4, 4, 8, 9)])
        ang, off = BOD['wedge']; off = np.array([0.25, 0.25, 2.2])
        for sl in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
            r = dict(sliver=sl)
            for f in forms:                       # tip of the wedge pushed through the face's start: only a sliver at the far end stays wet
                a = ang + 0.1; n = np.stack([np.cos(a), np.sin(a)], 1)
                tip = np.linalg.solve(n[:2], off[:2])          # tip at (10 - sl, 7), body to its left: the face y = 7, 9 < x < 10 keeps a sliver
                c = np.array([10.0 - sl, 7.0]) - tip
                p = Pose(me, [polybody(c, a, off)], 1.0, f); S = Sys(p, Q, {})
                r[f] = patches(S)[0]; r[f + '_nz'] = (patches.nz, patches.zero); r[f + '_cond'] = cond(S)
                r[f + '_l'] = min(float(D['l']) for D in p.fd if D is not None)
            R.append(r); print(r, flush=True)
        json.dump(R, open(out, 'w'))
