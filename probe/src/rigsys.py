"""The 2-D rig (boxq.py, arm BKS) at one level in the description kern.py reads, with a census of what the construction asks of the cut"""
import numpy as np, scipy.sparse as sp, bz, boxq, drv, bench_cases as bc
from bz import ber
def make(cid, pose, L=0, tol=1e-4, ng=10, reg='throat', arm='BKS'):
    case, rule, g = body(cid, reg); po = drv.pose_of(pose, case, 1.); p = boxq.BP(case, 1., po, rule, L, tol, ng); p.assemble(arm); return p
def body(cid, reg):
    k, *z = cid.split(':')
    if k == 'thin':                                                            # thin:<half width>:<half length>:<angle>: a needle-shaped body in the open
        c, r, g = drv.case_of('disc:1', 1., 8., 'none'); return dict(c, bodies=[bc.stadium(float(z[1]), float(z[0]), (.3, 9.2), float(z[2]))]), lambda p, X, hp: np.zeros(len(X), bool), None
    return drv.case_of(cid, 1., 8., reg)
def runs(p):
    """a leaf's fluid in separate bits: faces and solid edges joined where their ends meet, closed loops counted"""
    out = np.ones(p.nleaf, int); E = [[] for _ in range(p.nleaf)]
    for (A, B, o) in p.ST:
        for c in (int(o[0]), int(o[1])): E[c].append((0, A, B))
    for c in range(p.nleaf):
        q = E[c] + [(1, P, Q) for _, P, Q in p.WE[c]]; nr = len(E[c])
        if nr < 2 or len(q) == nr: continue
        V = np.array([v for _, a, b in q for v in (a, b)]); pr = list(range(len(q)))
        def rt(x):
            while pr[x] != x: x = pr[x]
            return x
        D = np.abs(V[:, None] - V[None]).max(-1); np.fill_diagonal(D, 9.)
        for i in range(len(V)):
            for j in np.flatnonzero(D[i] <= max(1e-11, 1.0001 * D[i].min()) * (D[i].min() < 1e-9)): pr[rt(i // 2)] = rt(j // 2)
        out[c] = max(1, len({rt(k) for k in range(nr)}))
    return out
def census(p):
    """faces with more than one wet stretch; leaves in several bits; leaf faces whose midpoint is no unknown of its own (level jumps)"""
    keys = {}
    for A, B, o in p.ST: keys.setdefault(tuple(int(v) for v in o), []).append((A, B))
    h1 = [k for k, v in keys.items() if len(v) > 1]; bits = runs(p); jump = set(); nj = 0
    for (c, o, d, s) in keys:
        if p.lv[c] != p.lv[o]: nj += 1; jump |= {c, o}
    return dict(leaves=p.nleaf, faces=len(keys), h1_faces=len(h1), h1_cells=len({c for k in h1 for c in k[:2]}), h2_cells=int((bits > 1).sum()), jump_faces=nj, jump_cells=len(jump), odd=len(p.odd), refused=len(jump | set(p.odd))), bits, h1
class RigSys:
    def __init__(q, p, stiff=None):
        q.p = p; q.cen_, q.bits, q.h1 = census(p); nn = p.nn; nc = p.nleaf; dK = p.K.diagonal().copy(); q.mult = np.ones(nc)
        if stiff: q.mult[stiff[0]] = stiff[1]; dK = np.zeros(p.ns); [np.add.at(dK, z[0], q.mult[c] * (z[2][:, :2 * z[1]] ** 2).sum(0)) for c, z in enumerate(p.cells)]
        al = q.al = np.flatnonzero(dK > 0); loc = np.full(p.ns, -1); loc[al] = np.arange(len(al)); q.loc = loc; q.n = len(al); q.sc = 1 / np.sqrt(dK[al]); q.lf = []; Lv = [[] for _ in range(q.n)]; inv = {}
        for (k, I, J), u in p.num.items(): inv[u] = (I, J)
        q.bub = []; r_, c_, v_ = [], [], []; q.KL = np.zeros((q.n, p.nl)); q.LLm = np.zeros((p.nl, p.nl)); q.odd = set(p.odd)
        for c, (dof, m, D, V, Cl, G) in enumerate(p.cells):
            d = loc[dof]; assert (d >= 0).all(); M = D.T @ D * q.mult[c]; Ke = M[:2 * m, :2 * m] * q.sc[d][:, None] * q.sc[d]; q.KL[d] += M[:2 * m, 2 * m:] * q.sc[d][:, None]; q.LLm += M[2 * m:, 2 * m:]; s = slice(p.st[c], p.st[c + 1]); W = p.W[s]; X = p.X[s] / p.h0 - p.i0
            q.lf.append(dict(R=D[:, :2 * m] * np.sqrt(q.mult[c]) * q.sc[d], ij=(int(p.li[c]) >> int(p.lv[c]), int(p.lj[c]) >> int(p.lv[c])), lv=int(p.lv[c]), dof=d, Ke=Ke, area=float(W.sum()), cen=(W @ X) / W.sum())); r_.append(np.repeat(d, 2 * m)); c_.append(np.tile(d, 2 * m)); v_.append(Ke.ravel())
            for u in d: Lv[u].append(c)
            nd = dof[:m]; o = np.flatnonzero(p.cnt[nd] == 1); w_ = nd[o]
            # the own function in the middle of the box, by its place in the list (not by size)
            if c in p.OS: S = p.OS[c][1]; e = [bool(S[0].all()), bool(S[2].all()), bool(S[:, 0].all()), bool(S[:, 2].all())]; n0, n1 = 3 - e[0] - e[1], 3 - e[2] - e[3]; k = (n0 // 2) * n1 + n1 // 2; b = w_[min(k, len(w_) - 1)]
            else: b = p.num[(int(p.lv[c]), 2 * int(p.li[c]) + 1, 2 * int(p.lj[c]) + 1)]
            q.bub.append((int(loc[b]), int(loc[b + nn])))
        cat = np.concatenate; q.K = sp.csr_matrix((cat(v_), (cat(r_), cat(c_))), (q.n, q.n)); q.leaves_of = [tuple(z) for z in Lv]; B = p.C[:, al].tocsr(); q.B = (B @ sp.diags(q.sc)).tocsr(); q.CL = p.CL
        own = p.cnt == 1; q.pos = [None] * q.n
        for u in range(q.n): g = al[u] % nn; q.pos[u] = inv[g] if not own[g] else (2 * int(p.li[Lv[u][0]]) + 1, 2 * int(p.lj[Lv[u][0]]) + 1)   # used at one level only
        # faces: one functional a face = the sum over its stretches (both leaves carry one set of rows)
        ends = {}
        for A, B_, o in p.ST: ends.setdefault(tuple(int(v) for v in o), []).append((A, B_))
        F = {}
        for c, o, d, sd, us, f in p.SF: g = F.setdefault((c, o, d, sd), {}); [g.__setitem__(int(u), g.get(int(u), 0.) + v) for u, v in zip(us, f)]
        q.L = p.Lf; q.big_jumps = 0; q.seg = []; q.face = []; q.vert = {}; on = []; grp = {}; q.body = lambda X: p.g.bodies
        for key, g in sorted(F.items()):
            c, o, d, sd = key; i, j = int(p.li[c]), int(p.lj[c]); e = ('V', i + sd, j) if d == 0 else ('H', i, j + sd); v0 = e[1:]; v1 = (v0[0], v0[1] + 1) if d == 0 else (v0[0] + 1, v0[1]); st = sorted(ends[key], key=lambda z: z[0][1 - d]); lo, hi = p.bx[c][2 - 2 * d], p.bx[c][3 - 2 * d]
            kc, ko = int(p.lv[c]), int(p.lv[o]); q.big_jumps += kc - ko > 1; A = ('v', *v0) if st[0][0][1 - d] == lo else q.solid(st[0][0]); Bn = ('v', *v1) if st[-1][1][1 - d] == hi else q.solid(st[-1][1])
            us = np.array(sorted(g)); vs = np.array([g[u] for u in us]); k = loc[us]; I, J = (2 * e[1], 2 * e[2] + 1) if d == 0 else (2 * e[1] + 1, 2 * e[2]); sg = 1. if sd else -1.; q.face.append((c, o, sg, k, vs * q.sc[k])); on.append((e[1] if d == 0 else e[2], kc, A, Bn))
            if kc > ko: grp.setdefault((o, d, sd), []).append((c, sg, k, vs * q.sc[k])); continue
            mid = loc[p.num[(kc, I, J)] + d * nn]
            q.seg.append(dict(edge=e, A=A, B=Bn, sgn=(1., -1.) if d == 1 else (-1., 1.), F=(k, vs * q.sc[k]), sides=((c, sg), (o, -sg)), fine=(c,), mid=int(mid)))
            for v in (A, Bn) if p.Lf == 0 else ():
                if v[0] == 'v': n_ = p.num[(0, 2 * v[1], 2 * v[2])]; q.vert[v[1:]] = (int(loc[n_]), int(loc[n_ + nn]))
        # a coarser leaf's face before several finer ones: one own unknown (the coarser side's midpoint), one functional = the sum
        for (o, d, sd), z in sorted(grp.items()):
            g = {}
            for c, sg, k, f in z:
                for u, v in zip(k, f): g[int(u)] = g.get(int(u), 0.) + v
            us = np.array(sorted(g)); i, j = int(p.li[o]), int(p.lj[o]); I, J = (2 * (i + 1 - sd), 2 * j + 1) if d == 0 else (2 * i + 1, 2 * (j + 1 - sd)); mid = loc[p.num[(int(p.lv[o]), I, J)] + d * nn]; sg = z[0][1]
            q.seg.append(dict(edge=None, A=None, B=None, sgn=None, F=(us, np.array([g[u] for u in us])), sides=((z[0][0], sg), (o, -sg)), fine=tuple(c for c, *_ in z), mid=int(mid)))
        q.stars_by_support(EXs=p.ND)
        # a solid that no coarse face ends on
        nb = p.g.nb; met = {z for x, k, A, B in on if x % 2 ** (k + 1) == 0 for z in (A, B)}; q.h3 = [b for b in range(nb) if ('b', b) not in met]; q.patch = []
        for b in q.h3: k = [c for c in range(nc) if any(w[0] == b for w in p.WE[c])]; i, j = p.li[k] >> p.lv[k], p.lj[k] >> p.lv[k]; q.patch.append((int(i.min()), int(i.max()), int(j.min()), int(j.max())))
        q.coarse(own)
    def stars_by_support(q, EXs):
        """starl: (level, leaves): the support of every regular vertex function, then the four cells round every vertex of each coarser level whose cells hold finer leaves"""
        p = q.p; sup = {}
        for c, nd in enumerate(EXs):
            for u in nd: sup.setdefault(int(u), []).append(c)
        q.starl = [(k, tuple(sorted(sup[u]))) for (k, I, J), u in sorted(p.num.items()) if I % 2 == 0 and J % 2 == 0 and u in sup]; have = {z for _, z in q.starl}; q.nleafstar = len(q.starl)
        for k in range(p.Lf):
            an = {}; R = p.reg[k + 1]
            for c in range(p.nleaf):
                if p.lv[c] >= k: s = int(p.lv[c]) - k; an.setdefault((int(p.li[c]) >> s, int(p.lj[c]) >> s), []).append(c)
            for (vi, vj) in sorted({(i + a, j + b) for i, j in an for a in (0, 1) for b in (0, 1)}):
                cl = [(vi - a, vj - b) for a in (1, 0) for b in (1, 0)]
                if not p.free(k, 2 * vi, 2 * vj) or not any(R[2 * i, 2 * j] for i, j in cl): continue
                z = tuple(sorted(c for x in cl for c in an.get(x, [])))
                if z and z not in have: have.add(z); q.starl.append((k, z))
    def keep_trace(q):
        """a second writing of the coarse space: on every coarse edge touched by a cut leaf the whole normal trace of the leaves is kept (each unknown its own function); the tangential trace stays the coarse quadratic"""
        p = q.p; nn = p.nn; cc = lambda c: (int(p.li[c]) >> int(p.lv[c]) + 1, int(p.lj[c]) >> int(p.lv[c]) + 1); two = np.array([len({cc(c) for c in L}) > 1 for L in q.leaves_of]); cut = p.pc < 1 - 1e-9; row = {}; edge = {}; vtx = {}
        for (k, I, J), g in p.num.items():
            m = 2 ** (k + 2)
            for c in (0, 1):
                u = q.loc[g + c * nn]
                if u < 0 or not two[u]: continue
                a, b = I % m == 0, J % m == 0; assert a or b
                if a and b: vtx[(I // m, J // m, c)] = u
                else: e = ('V', I // m, J // m) if a else ('H', I // m, J // m); z = edge.setdefault(e, ([], [], [False])); z[0 if (c == 0) == a else 1].append(u); z[2][0] |= bool(cut[list(q.leaves_of[u])].any())
        ends = lambda e: ((e[1], e[2]), (e[1], e[2] + 1) if e[0] == 'V' else (e[1] + 1, e[2])); fl = {v for e, z in edge.items() if z[2][0] for v in ends(e)}; P = q.Pc.tocsr(); ix = {z: k for k, z in enumerate(q.cun)}; cols = {}; unit = []
        for (i, j, c), u in vtx.items():
            if (i, j) in fl: unit.append(u)
            else: cols.setdefault(ix[(2 * i, 2 * j, c)], []).append(u)
        for e, z in edge.items():
            fe = any(v in fl for v in ends(e))
            for w, us in enumerate(z[:2]):
                c = w if e[0] == 'V' else 1 - w
                if not us: continue
                if (z[2][0] and w == 0) or (fe and len(us) <= 3): unit += us; continue
                (a, b), (a2, b2) = ends(e)
                for t in ((2 * a, 2 * b, c), (a + a2, b + b2, c), (2 * a2, 2 * b2, c)): cols.setdefault(ix[t], []).extend(us)
        R, C, V = [], [], []; k = 0
        for t, us in sorted(cols.items()):
            v = P[us][:, t].toarray().ravel(); m = v != 0
            if m.any(): R += list(np.array(us)[m]); C += [k] * int(m.sum()); V += list(v[m]); k += 1
        for u in sorted(unit): R.append(u); C.append(k); V.append(1.); k += 1
        q.Pc = sp.csr_matrix((V, (R, C)), (q.n, k)); q.cun = [('t', a) for a in range(k)]; q.nunit = len(unit); q.trace = True
    def solid(q, X):
        p = q.p; W = p.g.W(X); d = [abs(float(b.sd(W[None])[0])) for b in p.g.bodies] + [abs(float(p.case['box'].sd(W[None])[0]))]; k = int(np.argmin(d)); return 'wall' if k == p.g.nb else ('b', k)
    def coarse(q, own):
        """coarse lattice functions in the leaves' unknowns; the part that lives in one leaf is moved into that leaf's box by values at nine points of the box"""
        p = q.p; nn = p.nn; T = {}; h = p.h0
        for c in range(p.nleaf):
            if c not in p.OS: continue
            nd = p.ND[c]; o, S = p.OS[c]; box = p.ext[c]; t = np.array([.11270166537925831, .5, .8872983346207417]); X = np.stack([a.ravel() for a in np.meshgrid(box[0] + t * (box[1] - box[0]), box[2] + t * (box[3] - box[2]), indexing='ij')], -1); x = (X - p.i0 * h) / p.hh[c] - (p.li[c], p.lj[c])
            Nl = ((ber(x[:, 0])[0][:, :, None] * ber(x[:, 1])[0][:, None, :]).reshape(-1, 9) @ p.EE[c])[:, o]; Nb = p.ownbox(c, X, S, box)[0]; T[c] = (nd[o], np.linalg.lstsq(Nb, Nl, rcond=None)[0])
        val = {}                                                              # control value of each unknown for a coarse function: tensor of halves
        def J(I, k):
            m = I // 2 ** (k + 2); e = 2. ** (k + 2); x, y = (I / e - m,) * 2 if I % 2 == 0 else ((I - 1) / e - m, (I + 1) / e - m); return [(2 * m + a, w) for a, w in enumerate(((1 - x) * (1 - y), x * (1 - y) + y * (1 - x), x * y)) if w]
        r, c, v = [], [], []; cq = {}
        for (k, I, K_), u in p.num.items():
            for a, wa in J(I, k):
                for b, wb in J(K_, k): r.append(u); c.append(cq.setdefault((a, b), len(cq))); v.append(wa * wb)
        P = sp.csr_matrix((v, (r, c)), (nn, len(cq))).tolil(); P = P.tocsr(); R, C, V = [], [], []; isown = np.zeros(nn, bool)
        for cc, (o, t) in T.items(): isown[o] = True; Y = t @ P[o].toarray(); a, b = np.nonzero(Y); R.append(o[a]); C.append(b); V.append(Y[a, b])
        Q = P.tocoo(); k = ~isown[Q.row]; R.append(Q.row[k]); C.append(Q.col[k]); V.append(Q.data[k]); R, C, V = map(np.concatenate, (R, C, V)); m = len(cq); P2 = sp.csr_matrix((np.r_[V, V], (np.r_[R, R + nn], np.r_[2 * C, 2 * C + 1])), (p.ns, 2 * m))[q.al]
        q.num = p.num; q.Pc = (sp.diags(1 / q.sc) @ P2).tocsr(); q.cun = [None] * (2 * m)
        for (a, b), z in cq.items(): q.cun[2 * z] = (a, b, 0); q.cun[2 * z + 1] = (a, b, 1)
