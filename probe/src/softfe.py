"""Finite elements for soft bodies in a closed room, one step: bricks fitted to every face, speed of degree p each way, pressure of full degree p - 1 inside each brick and free to jump between bricks. Volume is enforced by a penalty matrix plus exact multiplier steps; direct factor.
python softfe.py OUT.npz SCENE level [p] [symmetry axes, default y]        level scales every cell size
python softfe.py OUT.npz SCENE level p axes shell                            second mesh, one block; axes '-' for none
python softfe.py OUT.npz ball ratio al cells [p]"""
import sys, time, numpy as np, scipy.sparse as sp, pypardiso, psutil
import softscene as sc


def lag(p, x):
    n = np.arange(p + 1) / p; V = np.ones((len(x), p + 1)); D = np.zeros_like(V)
    for i in range(p + 1):
        o = [j for j in range(p + 1) if j != i]
        for j in o: V[:, i] *= (x - n[j]) / (n[i] - n[j])
        for k in o: D[:, i] += np.prod([(x - n[j]) / (n[i] - n[j]) for j in o if j != k], axis=0) / (n[i] - n[k])
    return V, D


import os; EDGE = float(os.environ.get('EDGE', .3))                    # cell size beside a load's edge
MESH = dict(first=1.2, slope=.9, top=1.1, band=0.)                                                     # first cell over the layer thickness, growth, largest cell, even-sized band in layer thicknesses


def cells(L, H):
    """cell ends between marked places L (place, size there); sizes grow linearly away from every place; at least H['min'] cells between neighbours"""
    out = [L[0][0]]; sl, top = H['slope'], H['top']
    for (a, _), (b, _) in zip(L[:-1], L[1:]):
        x = np.linspace(a, b, 4001); h = np.full_like(x, top)
        for q, s in L: h = np.minimum(h, s + sl * np.maximum(abs(x - q) - H.get('band', 0.), 0))
        c = np.r_[0, np.cumsum((1 / h[1:] + 1 / h[:-1]) / 2 * np.diff(x))]; n = max(H['min'], int(np.ceil(c[-1] - .15))); out += np.interp(np.arange(1, n + 1) / n * c[-1], c, x).tolist(); out[-1] = b
    return np.array(out)


class Tensor:
    """bricks on a mapped block grid. sym: axes halved at the body's middle (upper half kept)"""
    def __init__(s, S, lev, p=2, sym='y'):
        room = np.array(S['room']); al = S['al']; B = S['bodies']; c0 = np.mean([b['c'] for b in B], 0) if S['name'].count('frame') else np.array(B[0]['c']); s.c0 = c0; s.sym = ['xyz'.index(a) for a in sym]; s.p = p
        d = min(.04, MESH['first'] / np.sqrt(al) if al else 1.) / lev; H = dict(slope=MESH['slope'] / lev, top=MESH['top'] / lev, min=max(2, int(round(1.5 * lev))), band=MESH['band'] / np.sqrt(al) if al else 0.); s.bent = B[0]['kind'] == 'bent'; s.tilt = S.get('tilt', 0.); s.S = S
        s.pb = [np.stack([np.array(b['c']) - b['half'], np.array(b['c']) + b['half']]) for b in B]; s.reg = []                             # boxes on the flat grid
        for k, L in S['loads'].items():
            for q in L: s.reg.append((k, q, np.array(sc.body(S, q['on'])['c']) + np.array(q['box'])))
        g = []
        for a in range(3):
            m = {0.: .25 / lev if not al else 2 * d, room[a]: .25 / lev if not al else 2 * d}
            for r in s.pb: m.update({round(float(v), 12): d for v in r[:, a]})
            for _, _, r in s.reg:
                for v in r[:, a]: m.setdefault(round(float(v), 12), EDGE / lev)
            if a in s.sym: v0 = round(float(c0[a]), 12); m = {v: h for v, h in m.items() if v > v0}; m[v0] = 1.1 / lev
            g.append(cells(sorted(m.items()), H))
        s.g = g; n = [len(x) - 1 for x in g]; gn = [np.r_[(x[:-1, None] + np.diff(x)[:, None] * np.arange(p) / p).ravel(), x[-1]] for x in g]; N = [len(x) for x in gn]; X = np.stack(np.meshgrid(*gn, indexing='ij'), -1).reshape(-1, 3); s.n = n
        I = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3); l = np.stack(np.meshgrid(*[np.arange(p + 1)] * 3, indexing='ij'), -1).reshape(-1, 3); s.EN = ((I[:, None] * p + l) @ np.array([N[1] * N[2], N[2], 1])).astype(np.int64)
        s.mid = np.stack([(g[a][:-1] + g[a][1:])[I[:, a]] / 2 for a in range(3)], 1); s.lo = np.stack([g[a][I[:, a]] for a in range(3)], 1); s.hi = np.stack([g[a][I[:, a] + 1] for a in range(3)], 1)
        s.wall = np.zeros(len(X), bool)
        for a in range(3): s.wall |= (X[:, a] == room[a]) | ((X[:, a] == 0) if a not in s.sym else False)
        s.plane = [(a, X[:, a] == g[a][0]) for a in s.sym]; s.X = s.map(X); s.tag = np.full(len(I), -1)
        for i, r in enumerate(s.pb): s.tag[s.inbox(r)] = i
        s.load = {}
        for k, q, r in s.reg: s.load.setdefault(k, []).append((np.nonzero(s.inbox(r))[0], q))
    def inbox(s, r): return ((s.mid > r[0]) & (s.mid < r[1])).all(1)
    def map(s, X):
        X = X.copy(); b = s.S['bodies'][0]; c = np.array(b['c']); h = np.array(b['half']); room = np.array(s.S['room'])
        if s.bent:
            q = X - c; k = np.clip(q, -h, h); k[:, 1] = q[:, 1]; w = np.ones(len(X))
            for a in (0, 2): w = w * np.where(q[:, a] > h[a], (room[a] - X[:, a]) / (room[a] - c[a] - h[a]), np.where(q[:, a] < -h[a], X[:, a] / (c[a] - h[a]), 1))
            return X + w[:, None] * (sc.place(b, k) - c - k)
        if s.tilt:
            q = X - c; r = np.hypot(q[:, 0], q[:, 2]); r1 = np.hypot(h[0], h[2]) * 1.02; r2 = .985 * min(c[0], room[0] - c[0], c[2], room[2] - c[2]); y = np.clip((r - r1) / (r2 - r1), 0, 1); t = s.tilt * (1 - y * y * (3 - 2 * y)); C, D = np.cos(t), np.sin(t); return c + np.stack([C * q[:, 0] + D * q[:, 2], q[:, 1], -D * q[:, 0] + C * q[:, 2]], 1)
        return X
    def opens(s):
        """for each opening: (bricks, axis) of the grid faces that fill it; the face is the brick's upper one"""
        o = []
        for k in s.S['opens']:
            c, e1, e2 = (np.array(k[n], float) for n in ('corner', 'e1', 'e2')); a = int(np.argmax(np.abs(np.cross(e1, e2)))); lo = np.minimum(c, c + e1 + e2); hi = np.maximum(c, c + e1 + e2)
            if s.bent: lo[2], hi[2] = 0., np.array(s.S['bodies'][0]['c'])[2] - s.S['bodies'][0]['half'][2]
            t = [i for i in range(3) if i != a]; at = c[a]; o.append((k['name'], np.nonzero((np.abs(s.hi[:, a] - at) < 1e-9) & ((s.mid[:, t] > lo[t]) & (s.mid[:, t] < hi[t])).all(1))[0], a))
        return o


class Ball:
    """soft ball radius 1 in a round room radius 3: a middle cube, shells to the ball, shells to the room; upper half in y kept"""
    def __init__(s, ratio, al, nt, nr, p=2):
        s.p = p; s.S = dict(name='ball', al=al, room=[0], bodies=[dict(name='ball', ratio=ratio, c=[0, 0, 0])], opens=[]); s.c0 = np.zeros(3); s.sym = [1]; k = np.pi / 4; T = np.tan; d = min(.12, 1.2 / np.sqrt(al) if al else 1) * 8 / nt; H = dict(slope=.9 * 8 / nt, top=.8 * 8 / nt, min=2); g1 = cells([(.5, .25), (1., d)], H); g2 = cells([(1., d), (3., 2 * d if al else .4)], H); g = np.r_[g1, g2[1:]]
        l = np.stack(np.meshgrid(*[np.arange(p + 1) / p] * 3, indexing='ij'), -1).reshape(-1, 3); E = []; tag = []; u = np.linspace(-1, 1, nt + 1)
        def dirn(C): t = T(k * C); return t / np.sqrt((t * t).sum(-1, keepdims=True))
        def inner(C): m = np.abs(C).max(-1, keepdims=True); return .5 * (.8 * C + .2 * m * dirn(np.where(m > 0, C / np.where(m > 0, m, 1), 1.)) * np.sqrt(3) * .8)
        for i in range(nt):
            for j in range(nt):
                for m in range(nt): E.append(inner(np.array([u[i], u[j], u[m]]) + 2 / nt * l)); tag.append(0)
        for a in range(3):
            for sg in (-1, 1):
                b, c = [(1, 2), (2, 0), (0, 1)][a]
                for i in range(nt):
                    for j in range(nt):
                        C = np.empty((len(l), 3)); C[:, a] = sg; C[:, b] = sg * (u[i] + 2 / nt * l[:, 0]); C[:, c] = u[j] + 2 / nt * l[:, 1]
                        for m in range(len(g) - 1):
                            r = (g[m] + (g[m + 1] - g[m]) * l[:, 2])[:, None]; o = r * dirn(C); w = np.clip((r - .5) / .5, 0, 1); E.append(np.where(r < 1, (1 - w) * inner(C) + w * dirn(C), o)); tag.append(0 if g[m + 1] <= 1 else -1)
        E = np.array(E); tag = np.array(tag); keep = E[:, :, 1].mean(1) > 0; E = E[keep]; join(s, E, tag[keep], lambda X: np.linalg.norm(X, axis=1) > 3 - 1e-7); s.plane = [(1, np.abs(s.X[:, 1]) < 1e-7)]; s.n = (nt, len(g1) - 1, len(g2) - 1)
        i = np.nonzero(s.tag == 0)[0]; Z = np.zeros((3, 3)).tolist(); s.load = {k: [(i, dict(f0=f, A=A, c=[0, 0, 0]))] for k, f, A in (('push', [0, 0, 1], Z), ('spin', [0, 0, 0], sc.AS['spin_z']), ('stretch', [0, 0, 0], sc.AS['stretch_z']))}
    def opens(s): return []


def join(M, E, tag, wall):
    """bricks given by their node places -> shared nodes"""
    r = np.rint(E.reshape(-1, 3) * 1e8).astype(np.int64); _, f, inv = np.unique(r, axis=0, return_index=True, return_inverse=True); M.X = E.reshape(-1, 3)[f]; M.EN = inv.reshape(len(E), -1); M.tag = tag; M.wall = wall(M.X)


class Shell:
    """second mesh for one block, any tilt: a block of bricks inside, shells from each face of the block to the same face of the room (straight lines)"""
    def __init__(s, S, lev, p=2, sym='y'):
        b = S['bodies'][0]; assert len(S['bodies']) == 1 and b['kind'] == 'box'; s.p = p; s.S = S; s.sym = ['xyz'.index(a) for a in sym]; s.c0 = np.array(b['c']); h = np.array(b['half']); al = S['al']; room = np.array(S['room']); d = min(.04, 1.2 / np.sqrt(al) if al else 1.) / lev
        H = dict(slope=.9 / lev, top=.5 / lev, min=2); u = cells([(0., .3 / lev), (1., d)], H); u = np.r_[-u[::-1], u[1:]]; r = cells([(0., d / 2.2), (1., (.25 if not al else 2 * d) / 2.2)], dict(slope=.9 / lev, top=.5 / lev, min=3)); n = len(u) - 1; l = np.stack(np.meshgrid(*[np.arange(p + 1) / p] * 3, indexing='ij'), -1).reshape(-1, 3); E = []; tag = []
        for i in range(n):
            for j in range(n):
                for k in range(n): a = np.array([u[i], u[j], u[k]]); z = np.array([u[i + 1], u[j + 1], u[k + 1]]); E.append(sc.place(b, (a + (z - a) * l) * h)); tag.append(0)
        for a in range(3):
            for sg in (-1, 1):
                v, w = [(1, 2), (2, 0), (0, 1)][a]
                for i in range(n):
                    for j in range(n):
                        C = np.empty((len(l), 3)); C[:, a] = sg; e, g = (v, w) if sg > 0 else (w, v); C[:, e] = u[i] + (u[i + 1] - u[i]) * l[:, 0]; C[:, g] = u[j] + (u[j + 1] - u[j]) * l[:, 1]; A = sc.place(b, C * h); O = room / 2 * (1 + C)
                        for k in range(len(r) - 1): m = (r[k] + (r[k + 1] - r[k]) * l[:, 2])[:, None]; E.append(A + m * (O - A)); tag.append(-1)
        E = np.array(E); tag = np.array(tag)
        for a in s.sym: assert not s.S.get('tilt') or a == 1; k = E[:, :, a].mean(1) > s.c0[a]; E, tag = E[k], tag[k]
        join(s, E, tag, lambda X: ((X < 1e-9) | (X > room - 1e-9)).any(1)); s.plane = [(a, np.abs(s.X[:, a] - s.c0[a]) < 1e-7) for a in s.sym]; s.n = (n, len(r) - 1); q = (E.mean(1) - s.c0) @ np.array(b['Q']); s.load = {}
        for k, L in S['loads'].items(): s.load[k] = [(np.nonzero((tag == 0) & (q > np.array(t['box'][0])).all(1) & (q < np.array(t['box'][1])).all(1))[0], t) for t in L]
    def opens(s): return []


class FE:
    def __init__(s, M):
        s.M = M; p = M.p; nq = p + 2; x, w = np.polynomial.legendre.leggauss(nq); x = (x + 1) / 2; w = w / 2; V, D = lag(p, x); q = np.stack(np.meshgrid(*[np.arange(nq)] * 3, indexing='ij'), -1).reshape(-1, 3); l = np.stack(np.meshgrid(*[np.arange(p + 1)] * 3, indexing='ij'), -1).reshape(-1, 3); T = [[(D if a == b else V)[q[:, b]][:, l[:, b]] for b in range(3)] for a in range(3)]
        s.w = w[q].prod(1); s.phi = np.prod([V[q[:, b]][:, l[:, b]] for b in range(3)], 0); s.dphi = np.stack([np.prod(t, 0) for t in T], -1); s.nn = (p + 1) ** 3; s.nq = nq ** 3; e = [(i, j, k) for i in range(p) for j in range(p) for k in range(p) if i + j + k < p]; s.e = np.array(e); S = M.S; s.al = S['al']
        r = [b['ratio'] for b in S['bodies']]; s.rigid = [i for i, a in enumerate(r) if a == 'rigid']; s.nu = np.array([1. if a == 'rigid' else float(a) for a in r] + [1.])[M.tag]; s.ne = len(M.EN); s.N = len(M.X); s.gam = s.nu + .1 * s.al
        s.rb = np.full(s.N, -1)
        for i in s.rigid: s.rb[np.unique(M.EN[M.tag == i])] = i
        s.vol = np.zeros(s.ne)
    def geo(s, c):
        Xe = s.M.X[s.M.EN[c]]; J = np.einsum('qan,eax->eqxn', s.dphi, Xe, optimize=True); det = np.linalg.det(J)
        if not (det > 0).all(): raise SystemExit('mesh folded')
        g = np.einsum('eqnx,qan->eqxa', np.linalg.inv(J), s.dphi, optimize=True); return np.einsum('qa,eax->eqx', s.phi, Xe, optimize=True), det * s.w, g, J
    def setup(s, par, pen):
        """par: dict axis -> +1 (even) or -1 (odd); numbering, matrix and factor"""
        M = s.M; nn = s.nn; ok = np.ones((s.N, 3), bool); ok[M.wall] = False
        for a, on in M.plane:
            for x in range(3):
                if (x == a) == (par[a] > 0): ok[on, x] = False
        ok[s.rb >= 0] = False; s.dof = np.full((s.N, 3), -1, np.int64); s.dof[ok] = np.arange(ok.sum()); n = int(ok.sum()); s.rd = {}
        for i in s.rigid:
            v = [n + 0 if False else None] * 6
            for k in range(6):
                if (s.rb == i).any() and all(par[a] * (1 if ((k < 3) == (k % 3 != a)) else -1) > 0 for a in M.sym if abs(M.S['bodies'][i]['c'][a] - M.c0[a]) < 1e-9): v[k] = n; n += 1
            s.rd[i] = v
        s.n = n; s.Bs = []; A = None; step = 1500 if nn == 27 else 300; acc = []; tri = np.triu_indices(3 * nn); np_ = len(s.e); br = [[], [], []]; s.parts = []
        for a in range(0, s.ne, step):
            c = np.arange(a, min(a + step, s.ne)); X, W, g, J = s.geo(c); m = len(c); s.vol[c] = W.sum(1); sw = np.sqrt(W); G = (g * sw[..., None, None]).reshape(m, s.nq, -1); H = np.matmul(G.transpose(0, 2, 1), G).reshape(m, 3, nn, 3, nn)                          # G index (x, a)
            K = H.transpose(0, 3, 2, 1, 4).copy(); d = H[:, 0, :, 0] + H[:, 1, :, 1] + H[:, 2, :, 2]; ph = s.phi * sw[..., None]; Ma = np.matmul(ph.transpose(0, 2, 1), ph)
            for x in range(3): K[:, x, :, x] += d
            Je = J.mean(1); xc = X.mean(1); y = np.einsum('enx,eqx->eqn', np.linalg.inv(Je), X - xc[:, None]) * 2; psi = np.stack([y[..., 0] ** i * y[..., 1] ** j * y[..., 2] ** k for i, j, k in s.e], -1); P = psi * sw[..., None]; L = np.linalg.cholesky(np.matmul(P.transpose(0, 2, 1), P)); B = np.linalg.solve(L, np.matmul(P.transpose(0, 2, 1), G))        # rows: orthonormal pressure functions
            K = (K.reshape(m, 3 * nn, 3 * nn) * s.nu[c, None, None]); 
            for x in range(3): K[:, x * nn:(x + 1) * nn, x * nn:(x + 1) * nn] += s.al * Ma
            K += pen * s.gam[c, None, None] * np.matmul(B.transpose(0, 2, 1), B); E = M.EN[c]; D = np.concatenate([s.dof[E, x] for x in range(3)], 1); R = s.rb[E]; hit = (R >= 0).any(1); todo = [(np.nonzero(~hit)[0], None)]
            for i in s.rigid: todo.append((np.nonzero((R == i).any(1))[0], i))
            for k, i in todo:
                if not len(k): continue
                if i is None: Ke, Be, De = K[k], B[k], D[k]
                else:
                    assert ((R[k] == i) | (R[k] < 0)).all(), 'a brick touches two rigid bodies'
                    T = s.tie(M.X[E[k]], R[k] == i, i); Te = np.zeros((len(k), 3 * nn, 3 * nn + 6)); Te[:, np.arange(3 * nn), np.arange(3 * nn)] = D[k] >= 0; Te[:, :, 3 * nn:] = T; Ke = np.matmul(Te.transpose(0, 2, 1), np.matmul(K[k], Te)); Be = np.matmul(B[k], Te); De = np.concatenate([D[k], np.tile([-1 if v is None else v for v in s.rd[i]], (len(k), 1))], 1)
                q = De.shape[1]; t = tri if q == 3 * nn else np.triu_indices(q); I, Jc, V = De[:, t[0]].ravel(), De[:, t[1]].ravel(), Ke[:, t[0], t[1]].ravel(); z = (I >= 0) & (Jc >= 0); I, Jc, V = I[z], Jc[z], V[z]; acc.append(sp.csr_matrix((V, (np.minimum(I, Jc), np.maximum(I, Jc))), shape=(n, n))); r = np.broadcast_to((c[k][:, None] * np_ + np.arange(np_))[..., None], Be.shape).ravel(); co = np.broadcast_to(De[:, None], Be.shape).ravel(); z = co >= 0; br[0].append(r[z]); br[1].append(co[z]); br[2].append(Be.ravel()[z])
            if len(acc) > 6: A = sum(acc[1:], acc[0]) if A is None else sum(acc, A); acc = []
        if acc: A = sum(acc[1:], acc[0]) if A is None else sum(acc, A)
        s.A = A.tocsr(); s.A.sort_indices(); s.B = sp.csr_matrix((np.concatenate(br[2]), (np.concatenate(br[0]), np.concatenate(br[1]))), shape=(s.ne * np_, n)); s.g = np.repeat(pen * s.gam, np_)[:, None]
        s.fac = pypardiso.PyPardisoSolver(mtype=2); s.fac.set_iparm(2, 3); s.fac.set_iparm(8, 2); s.fac.set_phase(12); s.fac._call_pardiso(s.A, np.zeros((n, 1)))
    def tie(s, X, on, i):
        """(e, 3 nn, 6): speeds of the tied nodes for V, w"""
        r = (X - np.array(s.M.S['bodies'][i]['c'])) * on[..., None]; Z = np.zeros((len(X), 3, s.nn, 6))
        for x in range(3): Z[:, x, :, x] = on
        for x, y, z in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): Z[:, x, :, 3 + y] = r[..., z]; Z[:, x, :, 3 + z] = -r[..., y]                          # w x r
        return Z.reshape(len(X), 3 * s.nn, 6)
    def inv(s, b): s.fac.set_phase(33); return s.fac._call_pardiso(s.A, np.asfortranarray(b))
    def gather(s, F):
        """(N, 3) nodal load -> unknowns"""
        o = np.zeros(s.n); k = s.dof >= 0; o[s.dof[k]] = F[k]
        for i in s.rigid:
            m = s.rb == i; r = s.M.X[m] - np.array(s.M.S['bodies'][i]['c']); v = np.r_[F[m].sum(0), np.cross(r, F[m]).sum(0)]
            for j, d in enumerate(s.rd[i]):
                if d is not None: o[d] += v[j]
        return o
    def spread(s, u):
        o = np.zeros((s.N, 3)); k = s.dof >= 0; o[k] = u[s.dof[k]]
        for i in s.rigid: m = s.rb == i; v = np.array([0 if d is None else u[d] for d in s.rd[i]]); o[m] = v[:3] + np.cross(v[3:], s.M.X[m] - np.array(s.M.S['bodies'][i]['c']))
        return o
    def solve(s, F, tol=1e-9):
        """F (n, k): speeds; conjugate gradients on the pressure"""
        u = s.inv(F); B = s.B; BT = B.T.tocsr(); r = B @ u; p = np.zeros_like(r); z = s.g * r; d = z.copy(); rz = (r * z).sum(0); w = (F * u).sum(0) ; it = 0; s.div = []
        while it < 60:
            s.div.append(np.sqrt((rz / w).max()))
            if s.div[-1] < tol: break
            q = s.inv(BT @ d); Sd = B @ q; a = rz / np.maximum((d * Sd).sum(0), 1e-300); p += a * d; u -= a * q; r -= a * Sd; z = s.g * r; n = (r * z).sum(0); d = z + n / np.maximum(rz, 1e-300) * d; rz = n; it += 1
        s.its = it; return u
    def nodal(s, part, i):
        F = np.zeros((s.N, 3))
        for a in range(0, len(i), 3000):
            c = i[a:a + 3000]; X, W, g, J = s.geo(c); f = sc.force(part, X) * W[..., None]; v = np.einsum('eqx,qa->eax', f, s.phi, optimize=True)
            for x in range(3): F[:, x] += np.bincount(s.M.EN[c].ravel(), v[..., x].ravel(), s.N)
        return F
    def fluxload(s, i, ax):
        p = s.M.p; nq = p + 2; x, w = np.polynomial.legendre.leggauss(nq); x = (x + 1) / 2; w = w / 2; V, D = lag(p, x); V1, _ = lag(p, np.ones(1)); t = [b for b in range(3) if b != ax]; q = np.stack(np.meshgrid(np.arange(nq), np.arange(nq), indexing='ij'), -1).reshape(-1, 2); l = np.stack(np.meshgrid(*[np.arange(p + 1)] * 3, indexing='ij'), -1).reshape(-1, 3); e = V1[0][l[:, ax]]
        f = lambda A, B: A[q[:, 0]][:, l[:, t[0]]] * B[q[:, 1]][:, l[:, t[1]]] * e; Xe = s.M.X[s.M.EN[i]]; T1 = np.einsum('qa,eax->eqx', f(D, V), Xe); T2 = np.einsum('qa,eax->eqx', f(V, D), Xe); n = np.cross(T1, T2) * w[q].prod(1)[None, :, None] * (-1 if ax == 1 else 1); v = np.einsum('eqx,qa->eax', n, f(V, V)); F = np.zeros((s.N, 3))
        for x in range(3): F[:, x] += np.bincount(s.M.EN[i].ravel(), v[..., x].ravel(), s.N)
        return F
    def energies(s, U):
        """U (k, N, 3): kinetic int u.u, dissipation of water and of each body, all bilinear"""
        k = len(U); nb = len(s.M.S['bodies']); K = np.zeros((k, k)); D = np.zeros((nb + 1, k, k)); div = np.zeros(k)
        for a in range(0, s.ne, 3000):
            c = np.arange(a, min(a + 3000, s.ne)); X, W, g, J = s.geo(c); Ue = U[:, s.M.EN[c]]; v = np.einsum('qa,keax->keqx', s.phi, Ue, optimize=True); G = np.einsum('eqya,keax->keqxy', g, Ue, optimize=True); E = G + G.swapaxes(-1, -2); K += np.einsum('keqx,leqx,eq->kl', v, v, W, optimize=True); div = np.maximum(div, np.abs(np.trace(G, axis1=-2, axis2=-1)).max((1, 2)))
            for b in range(-1, nb):
                m = s.M.tag[c] == b
                if m.any(): D[b] += np.einsum('keqxy,leqxy,eq->kl', E[:, m], E[:, m], W[m] * s.nu[c][m][:, None] / 2, optimize=True)
        return K, D


def run(M, pen=1e3, verbose=True):
    t0 = time.time(); F = FE(M); names = list(M.load); nl = len(names); NF = []; nb = len(M.S['bodies'])
    for k in names: NF.append(sum(F.nodal(q, i) for i, q in M.load[k]))
    op = M.opens(); OF = [F.fluxload(i, a) for _, i, a in op]
    import itertools; mult = 2 ** len(M.sym); C = np.zeros((nl, nl)); K = np.zeros((nl, nl)); D = np.zeros((nb + 1, nl, nl)); Q = np.zeros((len(op), nl)); info = []
    def parity(k):
        q = M.load[k][0]; o = []
        for a in M.sym:
            v = []
            m = np.ones(3); m[a] = -1
            for i, q in M.load[k]:
                f0, A, c = (np.array(q[n]) for n in ('f0', 'A', 'c')); d = c.copy(); d[a] = 2 * M.c0[a] - d[a]; t = [w for _, w in M.load[k] if np.allclose(w['c'], d) and ('box' not in q or np.allclose(np.abs(w['box']), np.abs(q['box'])))]; fm, Am = m * f0, m[:, None] * A * m; v.append(0)
                for w in t:
                    if np.allclose(fm, w['f0']) and np.allclose(Am, w['A']): v[-1] = 1
                    elif np.allclose(fm, -np.array(w['f0'])) and np.allclose(Am, -np.array(w['A'])): v[-1] = -1
            assert len(set(v)) == 1 and v[0], ('load without a parity', k); o.append(v[0])
        return tuple(o)
    P = [parity(k) for k in names]
    for par in sorted(set(P), reverse=True):
        j = [i for i in range(nl) if P[i] == par]; t1 = time.time(); F.setup(dict(zip(M.sym, par)), pen); t2 = time.time(); b = np.stack([F.gather(NF[i]) for i in j], 1); u = F.solve(b); C[np.ix_(j, j)] = mult * b.T @ u; U = np.stack([F.spread(u[:, i]) for i in range(len(j))]); k, d = F.energies(U); K[np.ix_(j, j)] = mult * k; D[(slice(None), *np.ix_(j, j))] = mult * d
        if all(v > 0 for v in par) and op: Q[:, j] = mult * np.array([[(f * w).sum() for w in U] for f in OF])
        gb = F.fac.iparm[17] * 8 / 1e9 if F.fac.iparm[17] > 0 else -1.; info.append((F.n, F.its, F.div[-1], gb, t2 - t1, time.time() - t2)); F.fac.free_memory(everything=True); bal = np.abs(np.diag(C)[j] - F.al * np.diag(K)[j] - np.diag(D.sum(0))[j]) / np.diag(C)[j]; print('parity', par, 'unknowns', F.n, 'steps', F.its, 'volume %.0e' % F.div[-1], 'factor GB %.1f' % gb, 's %.0f %.0f' % info[-1][4:], 'balance %.0e' % bal.max(), 'peak GB %.1f' % (psutil.Process().memory_info().rss / 1e9), flush=True)
    return dict(names=names, C=C, K=K / 2, D_water=D[-1], D_bodies=D[:-1], flux=Q, opens=[o[0] for o in op], cells=np.array(M.n), bricks=F.ne, info=np.array(info), sec=time.time() - t0)


if __name__ == '__main__':
    a = sys.argv
    if a[2] == 'ball': M = Ball(float(a[3]), float(a[4]), int(a[5]), 0, int(a[6]) if len(a) > 6 else 2)
    elif len(a) > 6 and a[6] == 'thin': MESH.update(first=2.2, slope=2.); M = Tensor(sc.get(a[2]), float(a[3]), int(a[4]), a[5].strip('-'))
    elif len(a) > 6 and a[6] == 'shell': M = Shell(sc.get(a[2]), float(a[3]), int(a[4]), a[5].strip('-'))
    else: M = Tensor(sc.get(a[2]), float(a[3]), int(a[4]) if len(a) > 4 else 2, a[5].strip('-') if len(a) > 5 else 'y')
    print(a[2], 'cells', M.n, 'bricks', len(M.EN), flush=True); R = run(M); np.savez(a[1], **R)
    for i, n in enumerate(R['names']): print('%-10s C %.7g  2K %.6g  water %.6g  bodies' % (n, R['C'][i, i], 2 * R['K'][i, i], R['D_water'][i, i]), *('%.6g' % v for v in R['D_bodies'][:, i, i]), ' flux', *('%.5g' % v for v in R['flux'][:, i]))
