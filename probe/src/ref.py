"""Reference: fitted moving mesh, curved quadratic triangles (velocity) with linear pressure, two-step time rule, bodies rigid, soft, or soft round a rigid core. One monolithic solve a step."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from pypardiso import PyPardisoSolver
def rule():
    a, b, c, d = .063089014491502, .249286745170910, .310352451033785, .053145049844816; P, W = [], []
    for z, w in ((a, .050844906370207), (b, .116786275726379)):
        for p in ((z, z, 1 - 2 * z), (z, 1 - 2 * z, z), (1 - 2 * z, z, z)): P.append(p); W.append(w)
    e = 1 - c - d
    for p in ((c, d, e), (d, c, e), (c, e, d), (e, c, d), (d, e, c), (e, d, c)): P.append(p); W.append(.082851075618374)
    return np.array(P), np.array(W)
Lq, Wq = rule(); l = Lq
N2 = np.stack([l[:, 0] * (2 * l[:, 0] - 1), l[:, 1] * (2 * l[:, 1] - 1), l[:, 2] * (2 * l[:, 2] - 1), 4 * l[:, 0] * l[:, 1], 4 * l[:, 1] * l[:, 2], 4 * l[:, 2] * l[:, 0]], 1)
Dl = np.zeros((len(l), 6, 3)); Dl[:, 0, 0], Dl[:, 1, 1], Dl[:, 2, 2] = 4 * l[:, 0] - 1, 4 * l[:, 1] - 1, 4 * l[:, 2] - 1
for k, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))): Dl[:, 3 + k, i], Dl[:, 3 + k, j] = 4 * l[:, j], 4 * l[:, i]
D2 = Dl[:, :, 1:] - Dl[:, :, :1]                                   # by the two free places
def geom(X, T):
    """gradients (t, q, 6, 2), weights (t, q)"""
    x = X[T]; J = np.einsum('qar,tac->tqcr', D2, x); d = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    if not d.min() > 0: raise RuntimeError('mesh folded')
    I = np.stack([np.stack([J[..., 1, 1], -J[..., 0, 1]], -1), np.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2) / d[..., None, None]; return np.einsum('qar,tqrc->tqac', D2, I), .5 * d * Wq
def solve(A, b):
    A = A.tocsr(); A.sort_indices(); p = PyPardisoSolver(mtype=11); x = p.solve(A, b); x = x + p.solve(A, b - A @ x); p.free_memory(everything=True); return x
def p2(X, T):
    """add mid nodes -> X, T6, edges (m, 2), node of each"""
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, i = np.unique(e, axis=0, return_inverse=True); i = i.ravel(); n = len(T); return np.concatenate([X, .5 * (X[u[:, 0]] + X[u[:, 1]])]), np.concatenate([T, len(X) + np.stack([i[:n], i[n:2 * n], i[2 * n:]], 1)], 1), u, len(X) + np.arange(len(u))
class Ref:
    """T6: fluid elements; bodies: dicts with c, mass, inertia, G, lam (rest-area moduli), rho, TS (soft elements or None), rig (nodes that move rigidly, core or face), face (all nodes of the wetted outline); wall: fixed nodes; mover: optional (s, pose predicted) -> all mesh places"""
    def __init__(s, X, TF, bodies, wall, rho, mu, start, acc=None, mover=None, hold=None, W=(0., 0.)):
        s.W = np.array(W, float)                               # drift of the box's frame: velocities kept are relative to it, places move with the sum
        s.X, s.TF, s.B, s.rho, s.mu, s.mover, s.hold = X.copy(), TF, bodies, rho, mu, mover, hold; n = s.n = len(X); s.X0 = X.copy(); s.v = start(X); s.v[wall] = 0; s.vm = s.v.copy(); s.Xm = X.copy(); s.wall = wall; s.t = 0.; s.dt0 = None
        pv = np.unique(TF[:, :3]); s.pid = np.full(n, -1); s.pid[pv] = np.arange(len(pv)); s.np = len(pv); s.pose = [np.r_[b['c'], 0.] for b in bodies]; s.posem = [q.copy() for q in s.pose]; s.U = [np.r_[start(np.array([b['c']]))[0], b['Om']] * (len(b['rig']) > 0) for b in bodies]; s.Um = [q.copy() for q in s.U]; s.acc = acc or [np.zeros(2)] * len(bodies)
        for b, p, U in zip(bodies, s.pose, s.U): r = X[b['rig']] - p[:2]; s.v[b['rig']] = U[:2] + U[2] * np.stack([-r[:, 1], r[:, 0]], 1); b['XR'] = X[b['rig']] - b['c']
        s.vm = s.v.copy(); used = np.unique(np.concatenate([TF.ravel()] + [b['TS'].ravel() for b in bodies if b.get('TS') is not None])); slave = np.concatenate([b['rig'] for b in bodies] + [wall]); s.free = np.setdiff1d(used, slave)
        for b in bodies:
            if b.get('TS') is not None: b['g0'], b['w0'] = geom(s.X0, b['TS'])
        s.log = []
    def mat(s, T, K, n=None): m = T.shape[1]; return sp.csr_matrix((K.ravel(), (np.repeat(T, m, 1).ravel(), np.tile(T, m).ravel())), (n or s.n,) * 2)
    def predict(s, dt, w):
        """places at the new time from known velocities"""
        ex = lambda a, b: a + dt * (s.W if len(a) == 2 or np.ndim(a) == 2 else np.r_[s.W, 0.]) + dt * ((1 + w / 2) * b[0] - w / 2 * b[1]); poses = [ex(p, (U, Um)) for p, U, Um in zip(s.pose, s.U, s.Um)]; Xn = s.X.copy()
        for b, p in zip(s.B, poses):
            if b.get('TS') is not None: k = np.unique(b['TS']); Xn[k] = ex(s.X[k], (s.v[k], s.vm[k]))
            if not b.get('slip'): c, q = np.cos(p[2]), np.sin(p[2]); Xn[b['rig']] = p[:2] + b['XR'] @ np.array([[c, q], [-q, c]])
            else: Xn[b['rig']] = p[:2] + b['XR']
        if s.mover: return s.mover(s, poses), poses
        T = s.TF[:, :3]; x = s.X[T]; e = x[:, [1, 2, 0]] - x[:, [2, 0, 1]]; A2 = (x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1]) - (x[:, 1, 1] - x[:, 0, 1]) * (x[:, 2, 0] - x[:, 0, 0]); K = np.einsum('tac,tbc->tab', e, e) / (2 * A2)[:, None, None] / A2[:, None, None]; L = s.mat(T, K); v = np.unique(T)
        F = np.concatenate([b['face'] for b in s.B]); fix = np.zeros(s.n, bool); fix[F] = True; fix[s.wall] = True; i, j = v[~fix[v]], v[fix[v]]; D = Xn - s.X; D[s.wall] = 0; D[i] = spl.splu(L[i][:, i].tocsc()).solve(-(L[i][:, j] @ D[j])); Z = s.X + D; Z[F] = Xn[F]
        for a, b, c in ((0, 1, 3), (1, 2, 4), (2, 0, 5)): m = s.TF[:, c]; k = ~fix[m]; Z[m[k]] = .5 * (Z[s.TF[k, a]] + Z[s.TF[k, b]])
        for b in s.B:
            if b.get('TS') is not None: k = np.unique(b['TS']); Z[k] = Xn[k]
        return Z, poses
    def step(s, dt):
        first = s.dt0 is None; w = 0. if first else dt / s.dt0; a0, a1, a2 = (1 + 2 * w) / (1 + w), -(1 + w), w * w / (1 + w); Xn, poses = s.predict(dt, w); n = s.n; W = (a0 * Xn + a1 * s.X + a2 * s.Xm) / dt; ve = (1 + w) * s.v - w * s.vm; hist = -(a1 * s.v + a2 * s.vm) / dt
        g, q = geom(Xn, s.TF); T = s.TF; c = np.einsum('qa,tac->tqc', N2, (ve + s.W - W)[T]); M = np.einsum('tq,qa,qb->tab', q, N2, N2); C = np.einsum('tq,qa,tqc,tqbc->tab', q, N2, c, g, optimize=True); Kd = np.einsum('tq,tqac,tqbd->tabcd', q, g, g, optimize=True); Lp = Kd[..., 0, 0] + Kd[..., 1, 1]
        Mm = s.mat(T, s.rho * M); A = s.mat(T, s.rho * (a0 / dt * M + C) + s.mu * Lp); blk = [[s.mat(T, s.mu * Kd[..., d, e_].transpose(0, 1, 2)) for e_ in (0, 1)] for d in (0, 1)]          # d v_e / d x_d against d phi / d x_e
        Avv = sp.bmat([[A + blk[0][0], blk[1][0]], [blk[0][1], A + blk[1][1]]]).tocsr(); PT = s.pid[T[:, :3]]; Bs = [sp.csr_matrix((np.einsum('tq,qa,tqb->tab', q, Lq, g[..., d], optimize=True).ravel(), (np.repeat(PT, 6, 1).ravel(), np.tile(T, 3).ravel())), (s.np, n)) for d in (0, 1)]; B = sp.hstack(Bs).tocsr(); load = np.concatenate([Mm @ hist[:, d] for d in (0, 1)])
        # bodies: soft parts' mass; rigid ones' numbers
        nb = len(s.B); fr = s.free; nf = len(fr); rows, cols, vals = [np.r_[fr, fr + n]], [np.arange(2 * nf)], [np.ones(2 * nf)]; MU = np.zeros(3 * nb); LU_ = np.zeros(3 * nb)
        for i, b in enumerate(s.B):
            r = Xn[b['rig']] - poses[i][:2]; k = b['rig']; o = 2 * nf + 3 * i; e1 = np.ones(len(k)); rows += [k, k + n, k, k + n]; cols += [0 * k + o, 0 * k + o + 1, 0 * k + o + 2, 0 * k + o + 2]; vals += [e1, e1, -r[:, 1], r[:, 0]]; m = np.array([b['mass'], b['mass'], b['inertia']]); MU[3 * i:3 * i + 3] = m * a0 / dt; LU_[3 * i:3 * i + 3] = -m * (a1 * s.U[i] + a2 * s.Um[i]) / dt; LU_[3 * i:3 * i + 2] += b['mass'] * s.acc[i] if len(k) else 0.
            if not len(k): MU[3 * i:3 * i + 3] = 1.                    # no rigid part: its three numbers stay 0
            if b.get('TS') is not None:
                Mb = s.mat(b['TS'], b['rho'] * np.einsum('tq,qa,qb->tab', b['w0'], N2, N2)); Avv = Avv + a0 / dt * sp.block_diag([Mb, Mb]); load = load + np.concatenate([Mb @ (hist[:, d] + s.acc[i][..., d]) for d in (0, 1)])
        P = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (2 * n, 2 * nf + 3 * nb)); D = sp.diags(np.r_[np.zeros(2 * nf), MU]); BP = B @ P; keep = np.arange(0 if any(b.get('TS') is not None for b in s.B) else 1, s.np); BP = BP[keep]       # with only rigid bodies one volume row follows from the others
        hk = None
        if getattr(s, 'fext', None): load = load + s.fext(Xn, s.t + dt).T.ravel()      # outside nodal force at the new time
        if s.hold is not None:                                      # a held or driven axis: velocity of the centre given
            hk = np.array([2 * nf + 3 * i + d for i in range(nb) for d in (0, 1)]); kk = np.setdiff1d(np.arange(2 * nf + 3 * nb), hk); given = np.zeros(2 * nf + 3 * nb); given[hk] = np.concatenate(s.hold)
        z = np.r_[ve[fr].T.ravel(), np.concatenate(s.U)]; z = np.where(np.isin(np.arange(len(z)), hk), given, z) if hk is not None else z; soft = [b for b in s.B if b.get('TS') is not None]; dh = -(a1 * s.X + a2 * s.Xm) / a0 + dt / a0 * s.W; v = (P @ z).reshape(2, n).T; pr = np.zeros(len(keep))
        for it in range(12):
            Kt = Avv; f = load - Avv @ v.T.ravel()
            for b in soft: fe, Ke = s.elastic(b, dh + dt / a0 * v); f = f - fe; Kt = Kt + dt / a0 * Ke
            rz = P.T @ f + np.r_[np.zeros(2 * nf), LU_] - D @ z; S = (P.T @ Kt @ P + D).tocsr(); rz = rz + BP.T @ pr; rp = -(BP @ z)
            if hk is not None: S = S[kk][:, kk]; Bk = BP[:, kk]; rz = rz[kk]
            else: Bk = BP
            q_ = solve(sp.bmat([[S, -Bk.T], [Bk, sp.csr_matrix((len(keep),) * 2)]]).tocsr() + sp.diags(np.r_[np.zeros(S.shape[0]), 1e-14 * np.ones(len(keep))]), np.r_[rz, rp]); dz = q_[:S.shape[0]]; pr = pr + q_[S.shape[0]:]
            if hk is not None: z[kk] += dz
            else: z = z + dz
            v = (P @ z).reshape(2, n).T
            if not soft or np.abs(dz).max() < 1e-9 * max(np.abs(z).max(), 1e-9): break
        else: raise RuntimeError('newton')
        s.Um, s.U = s.U, [z[2 * nf + 3 * i:2 * nf + 3 * i + 3].copy() for i in range(nb)]; pn = [-(a1 * p + a2 * pm) / a0 + dt / a0 * (U + np.r_[s.W, 0.]) for p, pm, U in zip(s.pose, s.posem, s.U)]; s.posem, s.pose = s.pose, pn
        Xk = Xn.copy()
        for b in soft: k = np.setdiff1d(np.unique(b['TS']), b['face']) ; Xk[k] = (dh + dt / a0 * v)[k]; Xk[b['face']] = (dh + dt / a0 * v)[b['face']]
        for b, p in zip(s.B, pn):
            if b.get('TS') is not None: c_, q2 = np.cos(p[2]), np.sin(p[2]); Xk[b['rig']] = p[:2] + b['XR'] @ np.array([[c_, q2], [-q2, c_]])
        s.vm, s.v, s.Xm, s.X = s.v, v, s.X, Xk; s.dt0 = dt; s.t += dt; s.log.append(s.read()); return it
    def elastic(s, b, x):
        g, w, T = b['g0'], b['w0'], b['TS']; F = np.einsum('tqac,tad->tqdc', g, x[T]); J = F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]
        if not J.min() > 0: raise RuntimeError('solid folded')
        G, lam = b['G'], b['lam']; G4, L4 = (np.reshape(z, (-1, 1, 1, 1)) if np.ndim(z) else z for z in (G, lam)); G2, L2 = (np.reshape(z, (-1, 1)) if np.ndim(z) else z for z in (G, lam)); Fi = np.stack([np.stack([F[..., 1, 1], -F[..., 1, 0]], -1), np.stack([-F[..., 0, 1], F[..., 0, 0]], -1)], -2) / J[..., None, None]; lj = np.log(J); S = G4 * F + (L2 * lj - G2)[..., None, None] * Fi; h = np.einsum('tqac,tqdc->tqad', g, Fi)         # Fi = inverse transpose
        f = np.einsum('tq,tqdc,tqac->tad', w, S, g, optimize=True); fe = np.zeros((s.n, 2)); np.add.at(fe, T, f); gg = np.einsum('tq,tqac,tqbc->tab', w, g, g, optimize=True) * (np.reshape(G, (-1, 1, 1)) if np.ndim(G) else G); K = np.einsum('tq,tqad,tqbe->tabde', L2 * w, h, h, optimize=True) + np.einsum('tq,tqae,tqbd->tabde', w * (G2 - L2 * lj), h, h, optimize=True); K[..., 0, 0] += gg; K[..., 1, 1] += gg
        return fe.T.ravel(), sp.bmat([[s.mat(T, K[..., d, e]) for e in (0, 1)] for d in (0, 1)]).tocsr()
    def read(s):
        """centre, velocity of the centre, spin (angular momentum over inertia) of each whole body"""
        o = []
        for b, p, U in zip(s.B, s.pose, s.U):
            if b.get('TS') is None: o.append([*p[:2], *U, p[2]]); continue
            w = b['rho'] * b['w0']; x, v = np.einsum('qa,tac->tqc', N2, s.X[b['TS']]), np.einsum('qa,tac->tqc', N2, s.v[b['TS']]); m = w.sum() + b['mass']; c = (np.einsum('tq,tqc->c', w, x) + b['mass'] * p[:2]) / m; V = (np.einsum('tq,tqc->c', w, v) + b['mass'] * U[:2]) / m; r, u = x - c, v - V; rc, uc = p[:2] - c, U[:2] - V
            L = (w * (r[..., 0] * u[..., 1] - r[..., 1] * u[..., 0])).sum() + b['mass'] * (rc[0] * uc[1] - rc[1] * uc[0]) + b['inertia'] * U[2]; I = (w * (r ** 2).sum(-1)).sum() + b['mass'] * rc @ rc + b['inertia']; o.append([*c, *V, L / I, p[2]])
        return o
def march(s, dt, T, grow=1.15, first=64):
    """steps grow from dt / first to dt, then even"""
    d = dt / first; ts = [0.]
    while d < dt and ts[-1] + d < T: ts.append(ts[-1] + d); d *= grow
    n = int(np.ceil((T - ts[-1]) / dt - 1e-9)); ts += list(ts[-1] + (T - ts[-1]) * np.arange(1, n + 1) / n); stop = 'end'
    for a, b in zip(ts[:-1], ts[1:]):
        try: s.step(b - a)
        except RuntimeError as e: stop = repr(e); break
    return stop, ts[1:len(s.log) + 1]
def mesh(outs, box, hf, amax, soft, core=None, rings=(1., 2.2, 3.8, 6.)):
    """outs: list of (outline kind and sizes for shapes.outline, centre, angle); hf: face spacing; soft: list of bool; core: radius of a rigid disc inside or None -> X, fluid T6, per body (TS, face nodes, core nodes)"""
    import triangle, shapes as sh; V, S, holes, reg_ = [np.array([[0, 0], [box[0], 0], [box[0], box[1]], [0, box[1]]], float)], [np.array([[0, 1], [1, 2], [2, 3], [3, 0]])], [], []; o = 4; fc = []
    for i, ((kind, kw), c, th) in enumerate(outs):
        P = sh.turn(sh.outline(kind, hf, **kw), th) + c; n = len(P); V.append(P); S.append(o + np.stack([np.arange(n), (np.arange(n) + 1) % n], 1)); fc.append((o, n)); o += n
        if soft[i]: reg_.append([*c, i + 1, .6 * (2.5 * hf) ** 2])
        else: holes.append(list(c))
        if kind == 'strip':
            Q, sg = sh.cuts(sh.outline(kind, hf, **kw), hf, kw['w'], kw['b']); V.append(sh.turn(Q, th) + c); S.append(sg + o - n); o += len(Q); reg_ += [[*(sh.turn(np.array([[x, 0.]]), th)[0] + c), i + 1, .6 * (2.5 * hf) ** 2] for x in (-(kw['a'] + kw['w']) / 2, (kw['a'] + kw['w']) / 2)]
        if soft[i] and core:
            Q = sh.outline('disc', hf, a=core) + c; m = len(Q); V.append(Q); S.append(o + np.stack([np.arange(m), (np.arange(m) + 1) % m], 1)); o += m; holes.append(list(c)); reg_[-1][:2] = list(np.asarray(c) + [0, (core + .5 * hf)])
    base = np.concatenate(V); extra = []
    for (a, n) in fc:                                              # layers of points outside each face
        P = base[a:a + n]; t = np.roll(P, -1, 0) - np.roll(P, 1, 0); nrm = np.stack([t[:, 1], -t[:, 0]], 1); nrm /= np.hypot(*nrm.T)[:, None]
        for k, r in enumerate(rings):
            Q = (P + r * hf * nrm)[::1 if r < 2 else 2]; d = np.min([np.hypot(*(Q[:, None] - base[None, b:b + m]).transpose(2, 0, 1)).min(1) for b, m in fc], 0); ok = (d > .95 * r * hf) & (Q > hf).all(1) & (Q < np.array(box) - hf).all(1); Q = Q[ok]
            if len(extra): D = np.hypot(*(Q[:, None] - np.concatenate(extra)[None]).transpose(2, 0, 1)).min(1); Q = Q[D > .55 * hf]
            extra.append(Q)
    v = np.concatenate([base] + extra); reg_.append([.01 * box[0], .01 * box[1], 99, amax]); d = dict(vertices=v, segments=np.concatenate(S), regions=np.array(reg_))
    if holes: d['holes'] = np.array(holes)
    r = triangle.triangulate(d, 'pq28Aa'); X, T, at = r['vertices'], r['triangles'].astype(np.int64), r['triangle_attributes'].ravel().round().astype(int); X, T6, ed, en = p2(X, T); wall = np.flatnonzero((abs(X[:, 0]) < 1e-9) | (abs(X[:, 0] - box[0]) < 1e-9) | (abs(X[:, 1]) < 1e-9) | (abs(X[:, 1] - box[1]) < 1e-9)); out = []
    TF = T6[at == 99]; nt = {}
    cnt = np.bincount(np.searchsorted(en, TF[:, 3:].ravel()), minlength=len(en)); bd = np.flatnonzero(cnt == 1); bn = np.unique(np.concatenate([ed[bd].ravel(), en[bd]])); bn = np.setdiff1d(bn, wall)
    for i, ((kind, kw), c, th) in enumerate(outs):
        q = sh.turn(X[bn] - c, -th); far = np.min([np.hypot(*(X[bn] - np.asarray(cc)).T) - (0 if i == j else -1e-9) for j, (_, cc, _) in enumerate(outs)], 0) if len(outs) == 1 else np.hypot(*(X[bn] - np.asarray(c)).T); mine = bn if len(outs) == 1 else bn[np.argmin([off(kk_, X[bn] - np.asarray(cc), tt) for kk_, cc, tt in outs], 0) == i]
        if kind in ('disc', 'ell'): z = sh.turn(X[mine] - c, -th); a = kw['a']; b = kw.get('b', a) if kind == 'ell' else a; z = z / np.sqrt((z[:, :1] / a) ** 2 + (z[:, 1:] / b) ** 2); X[mine] = sh.turn(z, th) + c
        TS = T6[at == i + 1] if soft[i] else None; cn = None
        if soft[i] and core:
            u = np.unique(TS); cn = u[np.hypot(*(X[u] - c).T) < core * 1.0001 + 1e-9]; e2 = np.hypot(*(X[cn] - c).T); X[cn] = c + (X[cn] - c) * (core / e2)[:, None]
        out.append((TS, mine, cn))
    return X, TF, out, wall
def off(o, x, th):
    "distance from a disc's or ellipse's outline, about: which body a face node belongs to (nearest centre is wrong for near bodies of unequal size)"
    import shapes as sh; a = o[1]['a']; b = o[1].get('b', a) if o[0] == 'ell' else a; z = sh.turn(x, -th); return abs(np.sqrt((z[:, 0] / a) ** 2 + (z[:, 1] / b) ** 2) - 1) * min(a, b)
def polygon(kind, kw):
    """area, second moment about the centroid of the true shape"""
    if kind == 'disc': a = kw['a']; return np.pi * a * a, np.pi * a ** 4 / 2
    if kind == 'ell': a, b = kw['a'], kw['b']; return np.pi * a * b, np.pi * a * b * (a * a + b * b) / 4
    import shapes as sh; P = sh.outline(kind, 1e9, **kw); Q = np.roll(P, -1, 0); w = P[:, 0] * Q[:, 1] - Q[:, 0] * P[:, 1]; return w.sum() / 2, (w * ((P * P).sum(1) + (P * Q).sum(1) + (Q * Q).sum(1))).sum() / 12
