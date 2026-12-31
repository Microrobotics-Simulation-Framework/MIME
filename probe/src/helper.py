"""Card 13: conjugate gradients on the unchanged energy with a helper matrix P = friction + squared slope of div A, solved exactly or by cheap sweeps."""
import sys, time, json, numpy as np, scipy.sparse as sp, pypardiso
from fadex import *; from run import scene, lines
def factor(A):
    d = 1 / np.sqrt(A.diagonal()); S = sp.triu(sp.diags(d) @ A @ sp.diags(d), format='csr'); S.sort_indices(); ps = pypardiso.PyPardisoSolver(mtype=2); ps.factorize(S); return lambda r: d * ps.solve(S, d * r)
def cg(A, b, M, xs, most=3000):
    x = 0 * b; r = b.copy(); z = M(r); p = z.copy(); rz = r @ z; e0 = xs @ (A @ xs); hit = {}
    for it in range(1, most + 1):
        q = A @ p; al = rz / (p @ q); x += al * p; r -= al * q; e = x - xs; er = np.sqrt(max(e @ (A @ e), 0) / e0)
        for t in (1e-3, 1e-6):
            if er < t and t not in hit: hit[t] = it
        if 1e-6 in hit: break
        z = M(r); n = r @ z; p = z + n / rz * p; rz = n
    return ' '.join(f'{t:.0e}: {hit.get(t, ">" + str(most))}' for t in (1e-3, 1e-6))
def patches(s, w=2):
    """coat: all numbers at a corner and on its edges; room: 2 x 2 x 2 neighbouring splines' numbers"""
    m = s.m; T = s.T.tocsc(); own = np.asarray(abs(T).argmax(0)).ravel(); inv = {o: i for i, o in enumerate(own)}; L = []
    ev = [[] for _ in range(m.nv)]
    for e, (a, b) in enumerate(m.E): ev[a].append(e); ev[b].append(e)
    for v in range(m.nv):
        d = np.concatenate([4 * v + np.arange(4)] + [4 * m.nv + 2 * e + np.arange(2) for e in ev[v]]); i = [inv[q] for q in (4 * d[:, None] + np.arange(4)).ravel() if q in inv]
        if i: L.append(np.array(i))
    n = [q.n for q in s.ax]; nc = len(L)
    for a in range(n[0] - w + 1):
        for b in range(n[1] - w + 1):
            for c in range(n[2] - w + 1):
                q = [s.nC + 3 * (((a + i) * n[1] + b + j) * n[2] + c + k) + p for i in range(w) for j in range(w) for k in range(w) for p in range(3)]; i = [inv[z] for z in q if z in inv]
                if i: L.append(np.array(i))
    return L, nc
def coarse(s, step=2):
    """splines on every step-th line, written in both tables (coat by its own numbers, held ones left out)"""
    ax = []; 
    for a in s.ax: k = np.unique(np.append(np.arange(0, a.nc + 1, step), a.nc)); ax.append(Axis(a.l[k]))
    def full(a, x):
        c = np.clip(np.searchsorted(a.l, x) - 1, 0, a.nc - 1); v, d, _ = a.ev(c, x[:, None]); V, D = np.zeros((len(x), a.n)), np.zeros((len(x), a.n)); r = np.arange(len(x))[:, None]; V[r, c[:, None] + np.arange(4)] = v[:, 0]; D[r, c[:, None] + np.arange(4)] = d[:, 0]; return V, D
    m = s.m; cut = lambda x: np.clip(x, 0, None); PX = [full(ax[k], cut(m.X[:, k])) for k in range(3)]; PE = [full(ax[k], cut(m.emid[:, k])) for k in range(3)]
    t3 = lambda P, o: np.einsum('pi,pj,pk->pijk', P[0][o[0]], P[1][o[1]], P[2][o[2]]).reshape(len(P[0][0]), -1); nc = np.prod([a.n for a in ax])
    R = np.zeros((m.nd, nc)); R[:4 * m.nv:4] = t3(PX, (0, 0, 0)); g = [t3(PE, o) for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    for k in range(3): R[k + 1:4 * m.nv:4] = t3(PX, tuple(int(k == j) for j in range(3)))
    R[4 * m.nv::2] = sum(m.n1[:, [k]] * g[k] for k in range(3)); R[4 * m.nv + 1::2] = sum(m.n2[:, [k]] * g[k] for k in range(3)); R[np.abs(R) < 1e-14] = 0
    ins = []
    for a, c in zip(s.ax, ax): x = np.concatenate([a.l[:-1] + f * a.h for f in (.02, .3, .7, .98)]); ins.append(np.linalg.lstsq(full(a, x)[0], full(c, x)[0], rcond=None)[0])
    RR = sp.kron(sp.kron(*map(sp.csr_matrix, ins[:2])), sp.csr_matrix(ins[2]), 'csr'); I = sp.identity(3, format='csr'); W = sp.vstack([sp.kron(sp.csr_matrix(R), sp.csr_matrix(np.eye(4)[:, :3])), sp.kron(RR, I)], 'csr'); W.data[np.abs(W.data) < 1e-13] = 0
    # into the free numbers, with the coarse table's own wall and mirror rows
    P = []
    for c in range(3):
        ty = []
        for k in range(3):
            far = 'zero' if k == c else 'clamp'
            ty.append((far, far) if k == 2 else (('zero' if c == 0 else 'even', far) if k == 0 and s.way == 'x' else ('even' if k == c else 'zero', far)))
        P.append(sp.kron(sp.kron(ax[0].red(*ty[0]), ax[1].red(*ty[1])), ax[2].red(*ty[2]), 'csr'))
    n = nc; Q = sp.vstack([sp.csr_matrix((np.ones(n), (np.arange(n), np.arange(n) * 3 + c)), shape=(n, 3 * n)) for c in range(3)], 'csr'); W = W @ (Q.T @ sp.block_diag(P, 'csr'))
    T = s.T.tocsr(); N = sp.diags(1 / np.asarray(T.multiply(T).sum(0)).ravel()); return (N @ T.T @ W).tocsr()
class Sweep:
    """one forward pass over blocks, a coarse solve, one backward pass: symmetric"""
    def __init__(s, P, L, C=None, passes=1):
        s.P, s.L, s.C, s.k = P, L, C, passes; s.R = [P[i] for i in L]; s.I = [np.linalg.inv(r[:, i].toarray() + 1e-13 * np.diag(P.diagonal()[i])) for r, i in zip(s.R, L)]
        if C is not None:
            G = (C.T @ P @ C).toarray(); d = 1 / np.sqrt(np.maximum(np.diag(G), 1e-300)); G = G * d * d[:, None]; w, V = np.linalg.eigh(G); ok = w > 1e-11; V = V[:, ok] / np.sqrt(w[ok]); s.G = d[:, None] * V; s.nc = ok.sum()
    def __call__(s, r):
        x = np.zeros_like(r)
        for _ in range(s.k):
            for R, I, i in zip(s.R, s.I, s.L): x[i] += I @ (r[i] - R @ x)
        if s.C is not None: q = s.C.T @ (r - s.P @ x); x += s.C @ (s.G @ (s.G.T @ q))
        for _ in range(s.k):
            for R, I, i in zip(reversed(s.R), reversed(s.I), reversed(s.L)): x[i] += I @ (r[i] - R @ x)
        return x
def only(k):
    """sweeps on the energy itself, no helper matrix"""
    s = scene(**k); A, b = s.A, s.b; F, i = force(s, extra=True); xs = s.x; nm = json.dumps(k); print(f'HELP {nm} F {F:.5f} cond {i["cond"]:.1e} unknowns {len(b)}', flush=True); d = A.diagonal(); t0 = time.time()
    say = lambda t, M: print(f'HELP   {t:58s} {cg(A, b, M, xs)}  time {time.time() - t0:.0f}', flush=True)
    say('diagonal', lambda r: r / d); L, nc = patches(s); L3, _ = patches(s, 3); C2, C1 = coarse(s, 2), coarse(s, 1); print(f'HELP   blocks {len(L)}, largest {max(map(len, L))}; coarse {C2.shape[1]} and {C1.shape[1]}')
    say('corner blocks, no coarse grid', Sweep(A, L)); say('corner blocks + every second line', Sweep(A, L, C2)); say('corner blocks + every line', Sweep(A, L, C1)); say('corner blocks twice + every line', Sweep(A, L, C1, 2)); say('corner blocks, room 3x3x3 + every line', Sweep(A, L3, C1))
if __name__ == '__main__':
    for a in sys.argv[1:]:
        k = json.loads(a)
        if k.pop('only', False): only(k); continue
        s = scene(helper=True, **k); A, b, P = s.A, s.b, s.P; F, i = force(s, extra=True); xs = s.x; n = s.nco; nm = json.dumps(k); print(f'HELP {nm} F {F:.5f} cond {i["cond"]:.1e} unknowns {len(b)}', flush=True)
        _, ip = solve(P, b, extra=True); print(f'HELP   helper cond {ip["cond"]:.1e}', flush=True)
        say = lambda t, M: print(f'HELP   {t:58s} {cg(A, b, M, xs)}  time {time.time() - t0:.0f}', flush=True)
        blk = lambda Q: (lambda f, g: lambda r: np.concatenate([f(r[:n]), g(r[n:])]))(factor(Q[:n][:, :n]), factor(Q[n:][:, n:]))
        t0 = time.time(); d = A.diagonal(); say('diagonal', lambda r: r / d); say('energy, coat and room each exact', blk(A)); say('helper exact', factor(P)); say('helper, coat and room each exact', blk(P))
        L, nc = patches(s); C = coarse(s); L2 = L[:nc] + [np.arange(n, len(b))] if len(b) - n < 4000 else None
        S = Sweep(P, L, C); print(f'HELP   blocks {len(L)} largest {max(map(len, L))} coarse {S.nc}'); say('helper, corner blocks + coarse grid', S); say('helper, corner blocks, no coarse grid', Sweep(P, L)); say('helper, corner blocks twice + coarse grid', Sweep(P, L, C, 2))
        say('energy itself, corner blocks + coarse grid (control)', Sweep(A, L, C))
