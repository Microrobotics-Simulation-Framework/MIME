"""g3.py out.jsonl n Hc d tau: 3-D lattice toy for the price of redundant loop coordinates.
Unknowns: one flux a face of an n^3 box of unit cells, no flow through the walls. Rows: one a cell (net flux zero).
Coordinates: one number an interior edge (loops round edges), flux = curl. Energy: half the sum of squared face fluxes a cell.
Per patch: (D A D) w = lam N w modulo the common null space; counts of infinite and finite lam over tau."""
import sys, json, itertools, numpy as np, scipy.sparse as sp, scipy.linalg as sl
def build(n):
    eid = {}; pos = []; dr = []
    for d in range(3):
        rng = [range(n + 1)] * 3; rng[d] = range(n)
        for ijk in itertools.product(*rng):
            if all(0 < ijk[a] < n for a in range(3) if a != d): eid[(d, ijk)] = len(eid); p = np.array(ijk, float); p[d] += .5; pos.append(p); dr.append(d)
    fid = {}; r, c, v = [], [], []
    for d in range(3):
        a, b = (d + 1) % 3, (d + 2) % 3; rng = [range(n)] * 3; rng[d] = range(n + 1)
        for ijk in itertools.product(*rng):
            f = fid[(d, ijk)] = len(fid); e = lambda dd, sh: eid.get((dd, tuple(ijk[t] + (1 if t == sh else 0) for t in range(3)))) if sh is not None else eid.get((dd, ijk))
            # circulation round the face normal d: +edge a at base, +edge b shifted along a, -edge a shifted along b, -edge b at base
            for (k, s) in ((e(a, None), 1.), (e(b, a), 1.), (e(a, b), -1.), (e(b, None), -1.)):
                if k is not None: r.append(f); c.append(k); v.append(s)
    C = sp.csr_matrix((v, (r, c)), (len(fid), len(eid))); cells = []; rr, cc, vv = [], [], []
    for q, ijk in enumerate(itertools.product(range(n), repeat=3)):
        fs = []
        for d in range(3):
            for sh in (0, 1): f = fid[(d, tuple(ijk[t] + (sh if t == d else 0) for t in range(3)))]; fs.append(f); rr.append(q); cc.append(f); vv.append(2. * sh - 1)
        cells.append((ijk, fs))
    Dv = sp.csr_matrix((vv, (rr, cc)), (n ** 3, len(fid))); return C, Dv, np.array(pos), np.array(dr), cells
def ramp(x, a, b, d, lo, hi):
    w = np.ones_like(x)
    if a > lo: w = np.minimum(w, np.clip((x - (a - d)) / (2 * d), 0, 1))
    if b < hi: w = np.minimum(w, np.clip(((b + d) - x) / (2 * d), 0, 1))
    return w
def go(out, n, Hc, d, tau):
    C, Dv, pos, dr, cells = build(n); m = C.shape[1]; rows = float(abs(Dv @ C).max()); A = (C.T @ C * .5 * 2).toarray()   # each interior face lies in two cells: half + half
    k = n // Hc; ch = [(round(i * n / k), round((i + 1) * n / k)) for i in range(k)]; sq = []
    for ijk, fs in cells: G = np.sqrt(.5) * C[fs].toarray(); kk = np.flatnonzero(abs(G).sum(0) > 0); sq.append((kk, G[:, kk]))
    gdim = (n - 1) ** 3 if n > 8 else m - np.linalg.matrix_rank(A); res = []; W = np.zeros(m)
    for bx in itertools.product(ch, repeat=3):
        w = np.prod([ramp(pos[:, t], bx[t][0], bx[t][1], d, 0, n) for t in range(3)], 0); W += w; S = np.flatnonzero(w > 0); ins = np.zeros(m, bool); ins[S] = True; loc = np.full(m, -1); loc[S] = np.arange(len(S)); N = np.zeros((len(S),) * 2); nin = 0
        for kk, G in sq:
            if len(kk) and ins[kk].all(): N[np.ix_(loc[kk], loc[kk])] += G.T @ G; nin += 1
        D = w[S]; DAD = D[:, None] * A[np.ix_(S, S)] * D; Bm = N + DAD; e, U = np.linalg.eigh(Bm); keep = e > 1e-10 * e[-1]; Y = U[:, keep] / np.sqrt(e[keep]); th = np.linalg.eigvalsh(Y.T @ DAD @ Y); lam = th / np.maximum(1 - th, 1e-300)
        res.append(dict(box=bx, n=len(S), nin=nin, common_null=int((~keep).sum()), inf=int((th > 1 - 1e-9).sum()), fin=int(((lam > tau) & (th <= 1 - 1e-9)).sum()), rankA=int(np.linalg.matrix_rank(A[np.ix_(S, S)])), ramp_edges=int(((D < 1 - 1e-12)).sum())))
    o = dict(n=n, Hc=Hc, d=d, tau=tau, m=m, rows=rows, gauge_dim=int(gdim), kernel_dim=int(m - gdim), pou=float(abs(W - 1).max()), patches=res, D=sum(r['inf'] + r['fin'] for r in res), inf=sum(r['inf'] for r in res), fin=sum(r['fin'] for r in res))
    o['frac_of_kernel'] = o['D'] / o['kernel_dim']; open(out, 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')
    mid = max(res, key=lambda r: r['n']); print(f"n {n} Hc {Hc} d {d} tau {tau}: coords {m} gauge {gdim} kernel {m - gdim} rows {rows:.0e} | coarse {o['D']} = {o['inf']} inf + {o['fin']} finite = {100 * o['frac_of_kernel']:.0f} % of kernel | largest patch: n {mid['n']} common null {mid['common_null']} inf {mid['inf']} fin {mid['fin']} rank A_i {mid['rankA']}", flush=True)
if __name__ == '__main__': go(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]))
