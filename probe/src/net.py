"""Least-energy flows on a graph of cells with one carrier a face: maps written by face against a map by cell, exact rational reference.
python net.py OUT seed0 seed1 | python net.py OUT fill"""
import numpy as np, json, sys, heapq
from fractions import Fraction as Fr


def graph(seed, ring=None):
    rg = np.random.default_rng(seed)
    if ring:                                    # 3 x 3 cells, centre cut out: one closed loop of 8 cells, two throats on it
        n = 3; dead = {(1, 1)}
    else:
        n = int(rg.integers(4, 7)); dead = set()
        for _ in range(int(rg.integers(1, 4))):
            i, j = rg.integers(1, n - 1, 2); dead.add((int(i), int(j)))
            if rg.random() < 0.4 and i + 1 < n - 1: dead.add((int(i) + 1, int(j)))
    cells = [(i, j) for i in range(n) for j in range(n) if (i, j) not in dead]; cid = {c: k for k, c in enumerate(cells)}
    E = []
    for (i, j) in cells:
        for d in ((1, 0), (0, 1)):
            o = (i + d[0], j + d[1])
            if o in cid: E.append((cid[(i, j)], cid[o]))
    m = len(E); p = int(rg.choice([2, 3, 6])); a = np.ones(m)
    if ring:
        p = 2; a[E.index((cid[(0, 1)], cid[(0, 2)]))] = ring[0]; a[E.index((cid[(2, 0)], cid[(2, 1)]))] = ring[1]
    else:
        thin = rg.random(m) < 0.35; a[thin] = 10.0 ** (-12 * rg.random(int(thin.sum())))
    phi = a ** p; d = a ** p                       # flux of the carrier, its energy: capacity phi^2 / d = a^p
    Ec = np.zeros((m, m))
    for e in range(m):
        for f_ in range(e):
            if set(E[e]) & set(E[f_]): Ec[e, f_] = Ec[f_, e] = 0.12 * rg.choice([-1, 1])
    s = np.sqrt(d); K = (np.eye(m) + Ec) * np.outer(s, s)
    D = np.zeros((len(cells), m))
    for e, (u, v) in enumerate(E): D[u, e] = 1; D[v, e] = -1
    return dict(n=n, nc=len(cells), E=E, a=a, p=p, phi=phi, d=d, K=K, D=D, rg=rg, cid=cid)


def comps(nc, E):
    lab = -np.ones(nc, int); adj = [[] for _ in range(nc)]
    for e, (u, v) in enumerate(E): adj[u].append((v, e, 1.0)); adj[v].append((u, e, -1.0))
    k = 0
    for r in range(nc):
        if lab[r] < 0:
            lab[r] = k; st = [r]
            while st:
                i = st.pop()
                for b, e, sg in adj[i]:
                    if lab[b] < 0: lab[b] = k; st.append(b)
            k += 1
    return lab, adj


def exact(G, f, data):
    """least energy with D (phi x - data) = 0, in rationals; columns of f, data are cases"""
    m = len(G['E']); lab, _ = comps(G['nc'], G['E']); rows = [i for i in range(G['nc']) if i != int(np.nonzero(lab == lab[i])[0][0])]
    K = [[Fr(float(v)) for v in r] for r in G['K']]; ph = [Fr(float(v)) for v in G['phi']]
    C = [[Fr(int(G['D'][i, e])) * ph[e] for e in range(m)] for i in rows]; nr = len(rows); N = m + nr; nk = f.shape[1]
    M = [K[e] + [C[r][e] for r in range(nr)] + [Fr(float(f[e, k])) for k in range(nk)] for e in range(m)]
    for r in range(nr):
        rhs = [sum(Fr(int(G['D'][rows[r], e])) * Fr(float(data[e, k])) for e in range(m)) for k in range(nk)]
        M.append(C[r] + [Fr(0)] * nr + rhs)
    for c in range(N):
        pv = next(r for r in range(c, N) if M[r][c] != 0); M[c], M[pv] = M[pv], M[c]; inv = 1 / M[c][c]
        M[c] = [v * inv for v in M[c]]
        for r in range(N):
            if r != c and M[r][c] != 0:
                t = M[r][c]; M[r] = [x - t * y for x, y in zip(M[r], M[c])]
    return [[M[e][N + k] for e in range(m)] for k in range(nk)], K, ph


class Cyc:
    """d = f - Z M^-1 Z' W f on the closed walks of the forest of largest capacity"""
    def __init__(s, G):
        E = G['E']; m = len(E); nc = G['nc']; s.W = G['d'] / G['phi'] ** 2; par = list(range(nc)); adj = [[] for _ in range(nc)]; off = []
        def find(i):
            while par[i] != i: i = par[i]
            return i
        for e in np.argsort(s.W, kind='stable'):
            u, v = E[e]
            if find(u) == find(v): off.append(e)
            else: par[find(u)] = find(v); adj[u].append((v, e, 1.0)); adj[v].append((u, e, -1.0))
        dep = {}; up = {}
        for r in range(nc):
            if r in dep: continue
            dep[r] = 0; st = [r]
            while st:
                i = st.pop()
                for b, e, sg in adj[i]:
                    if b not in dep: dep[b] = dep[i] + 1; up[b] = (i, e, sg); st.append(b)
        Z = np.zeros((m, len(off)))
        for c, e in enumerate(off):
            u, v = E[e]; Z[e, c] = 1.0
            while u != v:
                if dep[v] >= dep[u]: i, q, sg = up[v]; Z[q, c] -= sg; v = i
                else: i, q, sg = up[u]; Z[q, c] += sg; u = i
        s.tadj = adj; s.Z = Z; M = Z.T @ (s.W[:, None] * Z); s.sc = 1 / np.sqrt(np.diag(M)) if len(off) else None
        s.L = np.linalg.cholesky(M * np.outer(s.sc, s.sc)) if len(off) else None
    def circ(s, v):
        if s.L is None: return 0 * v
        x = s.sc * (s.Z.T @ (s.W * v)); x = np.linalg.solve(s.L.T, np.linalg.solve(s.L, x)); return s.Z @ (s.sc * x)
    def T(s, r): return r - s.circ(r)


class Cell:
    """control: data summed by cell, potentials"""
    def __init__(s, G):
        s.D = G['D']; s.Wi = G['phi'] ** 2 / G['d']; s.Lp = np.linalg.pinv((s.D * s.Wi) @ s.D.T, rcond=1e-300, hermitian=True)
    def T(s, r): return s.Wi * (s.D.T @ (s.Lp @ (s.D @ r)))
    def circ(s, v): return v - s.T(v)


class CellG(Cell):
    """control, repaired: one cell of each connected set is the zero of the potential; scaled Cholesky of the rest"""
    def __init__(s, G):
        s.D = G['D']; s.Wi = G['phi'] ** 2 / G['d']; lab, _ = comps(G['nc'], G['E'])
        s.k = np.array([i for i in range(G['nc']) if i != int(np.nonzero(lab == lab[i])[0][0])], int)
        A = ((s.D * s.Wi) @ s.D.T)[np.ix_(s.k, s.k)]; s.sc = 1 / np.sqrt(np.diag(A)); s.L = np.linalg.cholesky(A * np.outer(s.sc, s.sc))
    def T(s, r):
        p = np.zeros(len(s.D)); x = s.sc * (s.D @ r)[s.k]; p[s.k] = s.sc * np.linalg.solve(s.L.T, np.linalg.solve(s.L, x)); return s.Wi * (s.D.T @ p)


class Flow:
    """sparse: cells eliminated one by one, data kept as flows on edges, potentials only as differences along edges"""
    def __init__(s, G):
        s.E = G['E']; s.nc = G['nc']; s.g = G['phi'] ** 2 / G['d']
    def T(s, r):
        g = [dict() for _ in range(s.nc)]; ph = [dict() for _ in range(s.nc)]
        for e, (u, v) in enumerate(s.E): g[u][v] = g[v][u] = s.g[e]; ph[u][v] = r[e]; ph[v][u] = -r[e]
        live = set(range(s.nc)); rec = []
        while live:
            k = min(live, key=lambda i: (len(g[i]), i)); live.discard(k); nb = list(g[k]); gk = dict(g[k]); pk = dict(ph[k]); Gk = sum(gk.values())
            rec.append((k, nb, gk, pk, Gk))
            for i in nb: del g[i][k]; del ph[i][k]
            for x, i in enumerate(nb):
                for j in nb[x + 1:]:
                    g[i][j] = g[j][i] = g[i].get(j, 0.0) + gk[i] * gk[j] / Gk
                    t = (gk[i] * pk[j] - gk[j] * pk[i]) / Gk; ph[i][j] = ph[i].get(j, 0.0) + t; ph[j][i] = -ph[i][j]
        dl = {}
        for k, nb, gk, pk, Gk in rec[::-1]:
            tot = sum(pk.values())
            for i in nb:
                v = (sum(gk[j] * dl[(j, i)] for j in nb if j != i) + tot) / Gk; dl[(k, i)] = v; dl[(i, k)] = -v
        return np.array([s.g[e] * dl[(u, v)] for e, (u, v) in enumerate(s.E)])
    def circ(s, v): return v - s.T(v)


def pcg(G, mp, fy, data, limit=300, stop=1e-10):
    Ky = G['K'] / np.outer(G['phi'], G['phi']); Wi = G['phi'] ** 2 / G['d']
    y = mp.T(data); y = y + mp.T(data - y)
    r = fy - Ky @ y; z = mp.circ(Wi * r); z = mp.circ(z); p = z.copy(); rz = r @ z; scale = np.sqrt(abs(fy @ (Wi * fy)) + abs(y @ (Ky @ y))) + 1e-300
    for k in range(limit):
        if not np.isfinite(rz): return y, k, False
        if np.sqrt(abs(rz)) <= stop * scale: return y, k, True
        q = Ky @ p; al = rz / (p @ q); y = y + al * p; r = r - al * q; z = mp.circ(Wi * r); z = mp.circ(z); rn = r @ z; p = z + (rn / rz) * p; rz = rn
    return y, limit, False


ARMS = (('cyc', Cyc), ('flow', Flow), ('cell', Cell))


def case(seed, ring=None):
    G = graph(seed, ring); rg = G['rg']; m = len(G['E']); lab, adj = comps(G['nc'], G['E'])
    o = dict(seed=seed, n=G['n'], cells=G['nc'], faces=m, p=G['p'], amin=float(G['a'].min()), capmin=float((G['a'] ** G['p']).min()),
             loops=int(m - G['nc'] + lab.max() + 1), ring=ring)
    fl = np.zeros(m)                                # unit flux between two cells, routed along a path of faces
    if ring: s0, t0 = G['cid'][(0, 0)], G['cid'][(2, 2)]
    else:
        big = np.nonzero(lab == np.bincount(lab).argmax())[0]; s0, t0 = map(int, rg.choice(big, 2, replace=False))
    prev = {s0: None}; st = [s0]
    while st:
        i = st.pop(0)
        for b, e, sg in adj[i]:
            if b not in prev: prev[b] = (i, e, sg); st.append(b)
    i = t0
    while prev[i] is not None: j, e, sg = prev[i]; fl[e] = sg; i = j
    ft = np.zeros(m); tadj = Cyc(G).tadj; prev = {s0: None}; st = [s0]      # the same demand routed along the forest of largest capacity
    while st:
        i = st.pop(0)
        for b, e, sg in tadj[i]:
            if b not in prev: prev[b] = (i, e, sg); st.append(b)
    i = t0
    while prev[i] is not None: j, e, sg = prev[i]; ft[e] = sg; i = j
    s = np.sqrt(G['d']); x0 = rg.standard_normal(m) / s
    data = np.stack([fl, G['phi'] * x0, 0 * fl, ft], 1); f = np.stack([s * rg.standard_normal(m) for _ in range(4)], 1); f[:, 0] = 0; f[:, 3] = 0
    X, K, ph = exact(G, f, data); o['arms'] = {}
    for name, cls in ARMS:
        res = []
        try:
            mp = cls(G)
            for k, kind in enumerate(('flux', 'white', 'load', 'fluxt')):
                y, it, ok = pcg(G, mp, f[:, k] / G['phi'], data[:, k])
                e = [Fr(float(y[i])) / ph[i] - X[k][i] if np.isfinite(y[i]) else None for i in range(m)]
                if any(v is None for v in e): res.append(dict(kind=kind, steps=it, stopped=ok, err=None)); continue
                en = sum(e[i] * sum(K[i][j] * e[j] for j in range(m)) for i in range(m)); rf = sum(X[k][i] * sum(K[i][j] * X[k][j] for j in range(m)) for i in range(m))
                wk = int(np.argmin(G['a'])); tw = X[k][wk] * ph[wk]
                res.append(dict(kind=kind, steps=it, stopped=bool(ok), err=float(en / rf) ** 0.5 if rf != 0 else float(en) ** 0.5,
                                weak_true=float(tw), weak_got=float(y[wk]), circ=float(np.abs(y).max())))
        except Exception as ex:
            res.append(dict(error=repr(ex)[:150]))
        o['arms'][name] = res
    return o


def fill(dim, n):
    idx = lambda *c: sum(v * n ** k for k, v in enumerate(c)); N = n ** dim; adj = [set() for _ in range(N)]
    for c in np.ndindex(*([n] * dim)):
        for k in range(dim):
            if c[k] + 1 < n:
                o = list(c); o[k] += 1; adj[idx(*c)].add(idx(*o)); adj[idx(*o)].add(idx(*c))
    edges0 = sum(len(a) for a in adj) // 2; hp = [(len(adj[i]), i) for i in range(N)]; heapq.heapify(hp); done = [False] * N; tot = 0; big = 0
    while hp:
        dg, k = heapq.heappop(hp)
        if done[k] or dg != len(adj[k]): continue
        done[k] = True; nb = adj[k]; tot += len(nb); big = max(big, len(nb))
        for i in nb:
            adj[i] |= nb; adj[i].discard(i); adj[i].discard(k); heapq.heappush(hp, (len(adj[i]), i))
    return dict(dim=dim, n=n, cells=N, faces=edges0, filled=tot, per_cell=tot / N, largest=big)


if __name__ == '__main__':
    if sys.argv[-1] == 'cellg': ARMS = (('cellg', CellG),); sys.argv.pop()
    with open(sys.argv[1], 'a') as fo:
        if sys.argv[2] == 'fill':
            for dim, n in ((2, 16), (2, 32), (2, 64), (2, 128), (3, 6), (3, 8), (3, 12), (3, 16), (3, 20)):
                o = fill(dim, n); fo.write(json.dumps(o) + '\n'); fo.flush(); print(o, flush=True)
        elif sys.argv[2] == 'ring':
            for r in ((1e-3, 1e-9), (1e-1, 1e-12), (1e-6, 1e-6), (1e-9, 1e-18), (1.0, 1e-9)):
                o = case(0, r); fo.write(json.dumps(o) + '\n'); fo.flush(); print(json.dumps(o)[:1500], flush=True)
        else:
            for sd in range(int(sys.argv[2]), int(sys.argv[3])):
                o = case(sd); fo.write(json.dumps(o) + '\n'); fo.flush()
                print(sd, o['cells'], o['faces'], 'p', o['p'], 'cap %.0e' % o['capmin'], ' | '.join(a + ' ' + ' '.join(('%s/%s' % ('%.0e' % r['err'] if r.get('err') is not None else 'nan', r['steps'] if r['stopped'] else 'no')) if 'kind' in r else r['error'][:40] for r in rs) for a, rs in o['arms'].items()), flush=True)
