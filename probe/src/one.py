"""Split tetrahedra alone (no fade). Cards 2 to 4: point force inside a told cube; flow-free combinations; two skins; a body with a hole."""
import sys, time, json, numpy as np, scipy.sparse as sp
from fadex import conical, solve, S6, Scene
from el import *
class One:
    def __init__(s, m, a=0.):
        s.m = m; lam, wq = conical(2); nt = m.nt; t = np.repeat(np.arange(nt), 12); sub = np.tile(np.arange(12), nt); K = np.zeros((nt, 84, 84)); s.a = a
        for z in range(0, nt, 200):
            r = np.arange(z, min(z + 200, nt)); i = np.isin(t, r); x = np.einsum('qa,pak->pqk', lam, m.SV[t[i], sub[i]]); v, g, H = m.table(t[i], sub[i], x)
            O, U = Scene.rows(s, g.reshape(-1, 28, 3), H.reshape(-1, 28, 6)); W = np.sqrt((m.vol[t[i], sub[i]][:, None] * wq).reshape(len(r), -1).repeat(3, 1)); B = O.reshape(len(r), -1, 84) * W[:, :, None]; K[r] = B.transpose(0, 2, 1) @ B
            if a: B = U.reshape(len(r), -1, 84) * W[:, :, None]; K[r] += a * B.transpose(0, 2, 1) @ B
        l = (3 * m.ld[:, :, None] + np.arange(3)).reshape(nt, -1); s.K = sp.csr_matrix((K.ravel(), (np.repeat(l, 84, 1).ravel(), np.tile(l, (1, 84)).ravel())), shape=(3 * m.nd,) * 2)
    def bc(s, cls):
        """cls(middle of face, axis) -> 'told' groups by name, or 'odd' (mirror); returns held numbers by name"""
        m = s.m; f = np.where(m.bf)[0]; X = m.X[m.F[f]]; ax = np.ptp(X, axis=1).argmin(1); mid = X.mean(1); r = {}
        ek = {tuple(e): i for i, e in enumerate(m.E)}
        for q, k, c in zip(f, ax, mid):
            nm = cls(c, k)
            if nm is None: continue
            H = r.setdefault(nm, np.zeros((m.nd, 3), bool)); v = m.F[q]; e = np.array([ek[(v[0], v[1])], ek[(v[0], v[2])], ek[(v[1], v[2])]]); ink = [j for j in range(3) if j != k]; ac = np.where(np.abs(m.n1[e, k]) > .5, 0, 1)
            for p in range(3):
                if nm == 'odd' and p == k: H[4 * v + 1 + k, p] = True; H[4 * m.nv + 2 * e + ac, p] = True; continue
                H[4 * v, p] = True
                for j in ink: H[4 * v + 1 + j, p] = True
                H[4 * m.nv + 2 * e + 1 - ac, p] = True
                if nm != 'odd' and p != k: H[4 * v + 1 + k, p] = True; H[4 * m.nv + 2 * e + ac, p] = True
        return r
    def nod(s, F, J):
        """numbers of a vector function F (n,3), J (n,3 slopes,3 parts)"""
        m = s.m; r = np.zeros((m.nd, 3)); r[:4 * m.nv:4] = F(m.X); G = J(m.X); Ge = J(m.emid)
        for k in range(3): r[k + 1:4 * m.nv:4] = G[:, k]
        r[4 * m.nv::2] = np.einsum('ek,ekp->ep', m.n1, Ge); r[4 * m.nv + 1::2] = np.einsum('ek,ekp->ep', m.n2, Ge); return r
def J_num(F, x, h=1e-5): return np.stack([(F(x + h * np.eye(3)[k]) - F(x - h * np.eye(3)[k])) / (2 * h) for k in range(3)], 1)
def point(n, shake=.12, seed=0):
    """box half side 1, cube half side .5, a force at the middle; quarter"""
    t0 = time.time(); l = np.linspace(0, 1, n + 1); z = np.linspace(-1, 1, 2 * n + 1); ins = lambda p: (np.abs(p) < .5).all(1); m = boxmesh(l, l, z, lambda p: ~ins(p), ((0, .5), (0, .5), (-.5, .5)), shake, seed); s = One(m)
    A = lambda x: np.stack([-x[:, 1], x[:, 0], 0 * x[:, 0]], 1) / np.linalg.norm(x, axis=1)[:, None]
    h = s.bc(lambda c, k: 'odd' if k < 2 and c[k] < 1e-9 else ('in' if np.abs(c).max() < .5 + 1e-9 else 'out')); held = h['odd'] | h['in'] | h['out']
    g = (s.nod(A, lambda x: J_num(A, x)) * (h['in'] | h['out']) * ~h['odd']).ravel(); fr = np.where(~held.ravel())[0]; K = s.K[fr][:, fr]; x, i = solve(K, -(s.K @ g)[fr], extra=True); y = g.copy(); y[fr] = x
    E = lambda x: np.stack([-x[:, 1] / 2, x[:, 0] / 2, 0 * x[:, 0]], 1); v = (s.nod(E, lambda x: J_num(E, x)) * h['in'] * ~h['odd']).ravel(); F = 4 * v @ (s.K @ y) / (8 * np.pi)
    lam, wq = conical(3); t = np.repeat(np.arange(m.nt), 12); sub = np.tile(np.arange(12), m.nt); e = q = eu = qu = 0
    for z in range(0, len(t), 3000):
        tt, ss = t[z:z + 3000], sub[z:z + 3000]; X = np.einsum('qa,pak->pqk', lam, m.SV[tt, ss]); va, gr, H = m.table(tt, ss, X); s.a = 1; O, U = Scene.rows(s, gr.reshape(-1, 28, 3), H.reshape(-1, 28, 6)); s.a = 0
        d = y.reshape(-1, 3)[m.ld[tt]].repeat(len(wq), 0); w = np.einsum('pifc,pfc->pi', O, d); u = np.einsum('pifc,pfc->pi', U, d); X = X.reshape(-1, 3); r = np.linalg.norm(X, axis=1)[:, None]
        we = 2 * np.stack([-X[:, 1], X[:, 0], 0 * X[:, 0]], 1) / r ** 3; ue = np.array([0, 0, 1.]) / r + X * X[:, 2:] / r ** 3; W = (m.vol[tt, ss][:, None] * wq).ravel()[:, None]
        e += (W * (w - we) ** 2).sum(); q += (W * we ** 2).sum(); eu += (W * (u - ue) ** 2).sum(); qu += (W * ue ** 2).sum()
    print(f'POINT n {n} cells {m.nt} free {len(fr)} strain error {np.sqrt(e / q):.4f} speed error {np.sqrt(eu / qu):.5f} force {100 * (F - 1):+.3f} % cond {i["cond"]:.2e} least face weight {m.minlam:.3f} time {time.time() - t0:.0f}', flush=True)
def count(s, held):
    fr = np.where(~held.ravel())[0]; K = s.K[fr][:, fr].toarray(); d = 1 / np.sqrt(np.diag(K)); w = np.linalg.eigvalsh(K * d * d[:, None]); w = np.maximum(w, 1e-300) / w[-1]; return len(fr), [int((w < 10. ** -k).sum()) for k in (12, 10, 8, 6, 4)], w[:4]
def skins(n, shake, hole=False, ring=1):
    """whole cube (or square ring) in a room, all potentials told; which combinations carry no flow; what the freed numbers change"""
    l = np.linspace(-1.5, 1.5, 3 * n + 1); lz = l
    if hole: ins = lambda p: (np.abs(p) < 1).all(1) & ~((np.abs(p[:, :2]) < .5).all(1)); l = np.linspace(-1.5, 1.5, 6 * n + 1); lz = np.array([-1, -.5, .5, 1.]) if n == 1 else np.linspace(-1, 1, 4 * n + 1); ins = lambda p: (np.abs(p[:, :2]) < 1).all(1) & (np.abs(p[:, 2]) < .5) & ~((np.abs(p[:, :2]) < .5).all(1))
    else: ins = lambda p: (np.abs(p) < .5).all(1)
    fx = (-1, -.5, 0, .5, 1); m = boxmesh(l, l, lz, lambda p: ~ins(p), (fx, fx, (-.5, .5)), shake, 1); s = One(m); top = lz[-1]
    out = lambda c, k: 'out' if (k < 2 and abs(abs(c[k]) - 1.5) < 1e-9) or (k == 2 and abs(abs(c[2]) - top) < 1e-9) else 'in'
    h = s.bc(out); held = h['in'] | h['out']; nm = ('ring' if hole else 'cube') + f' n {n} shaken {shake}'
    if m.nt < 1300: print(f'SKINS {nm}: cells {m.nt}, potential told: free, small (1e-12 -10 -8 -6 -4), least', count(s, held), flush=True); print('   nothing told:', count(s, held & False), flush=True)
    fr = np.where(~held.ravel())[0]; K = s.K[fr][:, fr]; way = 0
    for way, E in (('x', lambda x: np.stack([0 * x[:, 0], -x[:, 2], 0 * x[:, 0]], 1)), ('z', lambda x: np.stack([-x[:, 1] / 2, x[:, 0] / 2, 0 * x[:, 0]], 1))):
        C = [(s.nod(E, lambda x: J_num(E, x)) * h['in']).ravel()]
        for c in range(3): C.append((s.nod(lambda x: 0 * x + np.eye(3)[c], lambda x: np.zeros((len(x), 3, 3))) * h['in']).ravel())
        if hole:
            b = lambda y: np.where(np.abs(y) < .5, (1 - 2 * np.abs(y)) ** 2 * (1 + 4 * np.abs(y)) * 2, 0); F = lambda x: np.stack([0 * x[:, 0], b(x[:, 1]) * (x[:, 0] > 0), 0 * x[:, 0]], 1)
            db = lambda y: np.where(np.abs(y) < .5, -48 * y * (1 - 2 * np.abs(y)) , 0)
            def JF(x): r = np.zeros((len(x), 3, 3)); r[:, 1, 1] = db(x[:, 1]) * (x[:, 0] > 0); return r
            C.append((s.nod(F, JF) * h['in']).ravel())
        C = np.stack(C, 1); X = np.zeros_like(C)
        for j in range(C.shape[1]): x, i = solve(K, -(s.K @ C[:, j])[fr]); X[fr, j] = x
        Y = C + X; G = Y.T @ (s.K @ Y); f = lambda k: G[0, 0] - G[0, k] @ np.linalg.lstsq(G[np.ix_(k, k)], G[k, 0], rcond=1e-13)[0]
        print(f'FREED {nm} way {way}: force told {G[0, 0]:.5f}, constants freed {f([1, 2, 3]):.5f}' + (f', hole number freed {f([4]):.5f}, all {f([1, 2, 3, 4]):.5f}' if hole else ''), flush=True)
if __name__ == '__main__':
    for a in sys.argv[1:]:
        q = a.split(',')
        if q[0] == 'p': point(int(q[1]), float(q[2]) if len(q) > 2 else .12)
        if q[0] == 's': skins(int(q[1]), float(q[2]))
        if q[0] == 'h': skins(int(q[1]), float(q[2]), True)
