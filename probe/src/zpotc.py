"""The two functions of the shared interface: rest() and path()."""
import math, time
import numpy as np
import zpot_kern as kn, zpot_space as pot
from zpot_space import OPT, Space, Solver, direct, bits
from iface import Refused, placed, pose, rate, solid_at, rigid, nbody, nend, fill, held


class Field:
    """a solved field of one bit: unknowns per cell in raw terms, numbers of the curves, driven values"""
    def __init__(s, sp, A, X, U):
        s.sp = sp; n = A.nc * A.nt; s.X = np.einsum('zij,zjk->zik', A.B, X[:n].reshape(A.nc, A.nt, -1)); s.Z = X[n:] / A.dz[:, None]; s.U = np.asarray(U, float); s.ix = {c: k for k, c in enumerate(sp.cell)}; x = X[:n, 0].reshape(A.nc, A.nt); s.extra = float(np.einsum('zi,zij,zj->', x, A.Q, x))      # power lost to the ridge

    def __call__(s, P, key=None):
        """(columns, 4, points): velocity, 2 e_xy.. ; points must lie in this bit"""
        sp = s.sp; G = sp.G; h = sp.h; out = np.zeros((s.U.shape[1], 4, len(P)))
        if not len(P): return out
        q = np.floor((P - sp.off) / (h / 4)).astype(int); k = q[:, 0] * 1000003 + q[:, 1]; o = np.argsort(k, kind='stable'); b = np.r_[0, np.flatnonzero(np.diff(k[o])) + 1, len(o)]
        for a, e in zip(b[:-1], b[1:]):
            for a in range(a, e, 1500):
                m = o[a:min(a + 1500, e)]; p = P[m]; H, B, _, _ = G.shapes(p, sp.sel); c, N = pot.alive(p - sp.off, h, *q[m[0]]); C = np.array([s.X[s.ix[z]] if z in s.ix else np.zeros(s.X.shape[1:]) for z in c])
                out[:, :, m] = kn.field(H, B, G.bod, G.cen, G.num, N, p, sp.off + h * (np.array(c, float) + .5), h, sp.tf, sp.ta, sp.tb, C, s.Z, s.U)
        return out


def alive_bits(sc): return [(b, i) for b in bits(sc) for i in [[k for k in b[1]]] if any(sc['solids'][k]['body'] >= 0 for k in i) or (b[0][0] == 'h' and sc['solids'][b[0][1]]['body'] >= 0) or (b[0][0] == 'r' and room_ends(sc, b[0][1]))]


def room_ends(sc, r):
    p = np.asarray(sc['wall']['rooms'][r], float); return any(pot.on_end(a, c, e) for e in sc['wall']['ends'] for a, c in zip(p, np.roll(p, -1, 0)))


def counts(sp, S, t0):
    """declared counts of one bit: see RESULT"""
    A = S.A; tri = sum(R.shape[0] * R.shape[1] - R.shape[0] * (R.shape[0] - 1) // 2 if R.shape[0] <= R.shape[1] else R.size for R in A.R) + A.nc * A.nt * (A.nt + 1) // 2
    m = [held(l.S) for l in S.L]; pat = [l.pstore for l in S.L[:-1]]; co = fill(S.L[-1].S)['fill']; blk = sum(C.size for l in S.L[:-1] for _, _, _, C in l.pat); P = sum(p.nnz for p in S.P)
    t = 2 * tri + 4 * sum(pat) + 2 * blk + 2 * P + 2 * sum(m[:-1]) + 2 * co
    return dict(unknowns=A.n, matrix=tri, solver=sum(m[:-1]) + sum(pat) + P + co, geo=0, touched=t, setup=sp.work + 6. * sp.np * getattr(sp.G, "panels", 0), patches=float(sum(l.pwork for l in S.L[:-1]) + co), points=sp.np, cells=len(sp.cell), gathered=m[0], levels=[l.n for l in S.L], big=[l.big for l in S.L[:-1]], links=[float(q) for q in np.sort(S.L[0].link)[::-1][:12]] if len(S.L) > 1 else [])


HOW = 'matrix = triangles of the boxes (applied instead of the gathered matrix); solver = gathered matrices of all levels, patches, maps, coarse factor; setup includes 6 numbers a point and wall panel (gap functions); not in it: the mark, one direct solution in a smaller space'


def total(C):
    o = {k: sum(c[k] for c in C) for k in ('unknowns', 'matrix', 'solver', 'geo', 'touched', 'setup', 'patches', 'points', 'cells', 'gathered')}; o.update({k: [c[k] for c in C] for k in ('levels', 'big', 'links')}); return o


def differ(sp, L, k, Y, f, U):
    """largest change of a square's mean velocity, a column each: (columns,) absolute, and the true mean there"""
    n = L.nc * L.nt; Z = np.zeros((L.nc, sp.nt, Y.shape[1])); Z[:, k] = np.einsum('zij,zjk->zik', L.B, Y[:n].reshape(L.nc, L.nt, -1)); dX = Z - f.X; dZ = Y[n:] / L.dz[:, None] - f.Z; O = np.zeros_like(U); S = {}; G = sp.G
    for H, B_, N, cc, c, P, W, wo in sp.memo:
        ix = [f.ix[y] for y in c]; a = (H, B_, G.bod, G.cen, G.num, N, P, cc, sp.h, sp.tf, sp.ta, sp.tb); d = kn.field(*a, dX[ix], dZ, O)[:, :2]; v = kn.field(*a, f.X[ix], f.Z, U)[:, :2]
        q = np.floor((P.mean(0) - sp.off) / sp.h).astype(int); e = S.setdefault(tuple(q), [0., 0., 0.]); e[0] += W.sum(); e[1] = e[1] + d @ W; e[2] = e[2] + v @ W
    e = [z for z in S.values() if z[0] > .02 * sp.h ** 2]; return np.array([np.hypot(*(z[1] / z[0]).T) for z in e]), np.array([np.hypot(*(z[2] / z[0]).T) for z in e])


def reach(S, b):
    q = next(z for z in S if z['body'] == b); c = np.array(q['ref']); return np.hypot(*(np.array(q['disc'][:2]) - c)) + q['disc'][2] if q['disc'] else max(np.hypot(*(np.array(p) - c).T).max() for p in q['conv'])


def rest(sc, h=1., off=(0., 0.), t=0., pts=None, count=True, tell=True):
    nb, ne = nbody(sc), nend(sc); m = 3 * nb + ne; S = placed(sc, pose(sc, t)); R = np.zeros((m, m)); pts = np.zeros((0, 2)) if pts is None else np.asarray(pts, float); u = np.zeros((m, len(pts), 2)); C = []; it = []; fl = []; info = []; least = []; est = [0., 0.]
    for bit, _ in alive_bits(sc):
        sp = Space(sc, bit, S, h, off, keep=tell); sv = Solver(sp) if count else None; A = sv.A if count else sp.level(); U = np.hstack([np.eye(3 * nb), np.zeros((3 * nb, ne))]); b = np.zeros((A.n, m)); G = sp.G
        for e in range(ne): b[A.nc * A.nt:, 3 * nb + e] = G.Qz[e] / A.dz
        act = [k for k in range(m) if (k >= 3 * nb and k - 3 * nb in G.has) or (k < 3 * nb and k // 3 in set(G.bod.tolist()))]
        X = np.zeros((A.n, m)); X[:, act] = direct(A, U[:, act], b[:, act]); g, e = A.pair(X, U); z = X[A.nc * A.nt:] / A.dz[:, None]; r = np.vstack([g, G.Qz @ z]); 
        D = sum((lambda f: f.T @ f)(a @ X[ix] + T @ U) for a, T, ix in zip(A.R, A.T, A.ix)); r[:3 * nb, :3 * nb] = D[:3 * nb, :3 * nb]; r[3 * nb:, 3 * nb:] = D[3 * nb:, 3 * nb:]; R += r      # energy itself: error squared
        if len(pts):
            i = np.flatnonzero(kn.where(pts, G.seg, G.circ)); f = Field(sp, A, X, U)(pts[i]); u[:, i] = np.moveaxis(f[:, :2], 1, 2)
        least.append(G.least)
        if tell:                                   # the mark: a smaller space inside this one
            L, k = sp.less(); Y = direct(L, U[:, act], b[:0] if not ne else np.vstack([np.zeros((L.nc * L.nt, len(act))), b[A.nc * A.nt:, act] * A.dz[:, None] / L.dz[:, None]])) if ne else direct(L, U[:, act])
            E = sum(((a @ Y[ix] + T @ U[:, act]) ** 2).sum(0) for a, T, ix in zip(L.R, L.T, L.ix)); d0 = np.array([D[j, j] for j in act]); est[1] = max(est[1], float(np.max(np.abs(E - d0) / d0)))
            d, v = differ(sp, L, k, Y, Field(sp, A, X[:, act], U[:, act]), U[:, act]); sc_ = np.array([np.nan if j >= 3 * nb else 1. if j % 3 < 2 else reach(S, j // 3) for j in act]); s_ = np.where(np.isnan(sc_), v.max(0), sc_); est[0] = max(est[0], float((d / np.maximum(v, s_)).max()))
        if count: sv.scale = np.array([D[k, k] for k in act]); sv.solve(U[:, act], b[:, act], ref=X[:, act]); it.append(max(sv.true, key=lambda q: 1e9 if q is None else q)); C.append(counts(sp, sv, 0)); fl.append(fill(A.S))
    o = dict(R=R, u=u, vol=np.zeros((m, len(sc['wall']['rooms']) + sum(max(0, len(q['rim']) - 1) for q in sc['solids']))), warn=bool(max(est) > OPT['tell']), marks=dict(least=min(least, default=None), speed=est[0], force=est[1]), hmin=h, how=HOW)
    if count: o.update(total(C), iters=None if None in it else max(it, default=0), fill=sum(f['fill'] for f in fl), fillwork=sum(f['fillwork'] for f in fl), iters_each=it)
    return o


def path(sc, h=1., off=(0., 0.), dt=.01, steps=10, pts=None, every=1, t0=0., count=3, exact=False, tell=True):
    nb, ne = nbody(sc), nend(sc); rho = sc['rho']; free = [k for k, p in enumerate(sc['paths']) if 'free' in p]; pts = np.zeros((0, 2)) if pts is None else np.asarray(pts, float); B = alive_bits(sc)
    X = pose(sc, t0); q = np.zeros((nb, 3)); r = rate_(sc, t0)
    for k in range(nb):
        if k not in free: q[k] = r[k]
    nr = len(sc['wall']['rooms']) + sum(max(0, len(z['rim']) - 1) for z in sc['solids']); out = {k: [] for k in ('t', 'pose', 'q', 'F', 'Q', 'K', 'Kw', 'Kd', 'D', 'P', 'vol', 'new', 'gone', 'warn_each', 'steps_cg', 'least', 'est', 'Dr')}; us = []; tu = []; CC = []; true = []
    S = placed(sc, X); old = []
    for bit, _ in B:
        sp = Space(sc, bit, S, h, off); A = sp.level(); U = q.reshape(-1, 1) * 1.; old.append(Field(sp, A, direct(A, U), U))
    So, qo = S, q.copy()
    for n in range(1, steps + 1):
        t = t0 + n * dt; Y = pose(sc, t); r = rate_(sc, t)
        for k in range(nb):
            if k in free: Y[k] = X[k] + dt * q[k]
        X = Y; S = placed(sc, X); refs = [next(z['ref'] for z in So if z['body'] == k) for k in range(nb)]; J = []; F = np.zeros((nb, 3)); sys_ = np.zeros((3 * nb, 3 * nb)); rhs = np.zeros(3 * nb); fr = [3 * k + a for k in free for a in range(3)]; Up = np.zeros(3 * nb)
        for k in range(nb):
            if k not in free: Up[3 * k:3 * k + 3] = r[k]
        for (bit, _), fo in zip(B, old):
            def w(P, fo=fo):
                o = np.zeros((len(P), 2)); G = fo.sp.G; inn = kn.where(P, G.seg, G.circ); v = fo(P[inn])[0]; o[inn, 0] = v[0]; o[inn, 1] = v[1]; j = np.flatnonzero(~inn)
                if len(j):
                    s_ = solid_at(So, P[j])
                    for i in np.unique(s_[s_ >= 0]):
                        b = So[i]['body']
                        if b >= 0: o[j[s_ == i]] = rigid(P[j[s_ == i]], So[i]['ref'], qo[b])
                return o
            sp = Space(sc, bit, S, h, off, rho_dt=rho / dt, old=lambda P, w=w: w(P - dt * w(P)), keep=True); sv = Solver(sp); A = sv.A; nt = 1 + len(fr); U = np.zeros((3 * nb + 1, nt)); U[:3 * nb, 0] = Up; U[3 * nb, 0] = 1.
            for i, k in enumerate(fr): U[k, 1 + i] = 1.
            act = [0] + [1 + i for i, k in enumerate(fr) if k // 3 in set(sp.G.bod.tolist())]; Z = np.zeros((A.n, nt))
            if exact: Z[:, act] = direct(A, U[:, act]); sv.count = [0]
            else:
                ref = None
                if len(CC) < count * len(B): ref = direct(A, U[:, act]); sv.scale = sum(((a @ ref[ix] + T @ U[:, act]) ** 2).sum(0) for a, T, ix in zip(A.R, A.T, A.ix))
                Z[:, act] = sv.solve(U[:, act], ref=ref)
                if ref is not None: true.append(max(sv.true, key=lambda q: 1e9 if q is None else q))
            if len(CC) < count * len(B): c = counts(sp, sv, 0); c.update(fill(A.S)); CC.append(c)
            g, _ = A.pair(Z, U); J.append((sp, A, Z, U, g)); out['steps_cg'].append(max(sv.count))
            for i, k in enumerate(fr): sys_[:, k] += g[:3 * nb, 1 + i]
            rhs -= g[:3 * nb, 0]
        qn = r.copy()
        if free:
            Mq = sys_[np.ix_(fr, fr)].copy(); b = rhs[fr].copy()
            for i, k in enumerate(free):
                f = sc['paths'][k]['free']; m = np.array([f['mass'], f['mass'], f['inertia']]); Mq[range(3 * i, 3 * i + 3), range(3 * i, 3 * i + 3)] += m / dt; b[3 * i:3 * i + 3] += np.array(f['load']) + m / dt * q[k]
            v = np.linalg.solve(Mq, b).reshape(-1, 3)
            for i, k in enumerate(free): qn[k] = v[i]
        es = 0.; ef = []; new = []; e = np.zeros(4); uu = np.full((len(pts), 2), np.nan); co = np.r_[1., qn[free].ravel()] if free else np.ones(1)
        ins = np.zeros(len(pts), bool)
        for sp, A, Z, U, g in J:
            z = Z @ co; V = U @ co; F += (g @ co)[:3 * nb].reshape(nb, 3); f = Field(sp, A, z[:, None], V[:3 * nb, None]); new.append(f)
            for H, B_, N, cc, c, P, W, wo in sp.memo:
                v = kn.field(H, B_, sp.G.bod, sp.G.cen, sp.G.num, N, P, cc, h, sp.tf, sp.ta, sp.tb, np.array([f.X[f.ix[y]] for y in c]), f.Z, f.U)[0]; wo = wo.T
                e += [rho / 2 * W @ (v[0] ** 2 + v[1] ** 2), rho / 2 * W @ (wo[0] ** 2 + wo[1] ** 2), rho / 2 * W @ ((v[0] - wo[0]) ** 2 + (v[1] - wo[1]) ** 2), W @ (v[2] ** 2 + v[3] ** 2)]
            if tell:
                Ub = V[:, None]; L, k = sp.less(); y = direct(L, Ub); Ub3 = Ub[:3 * nb]; d, v = differ(sp, L, k, y, f, Ub3); sp_ = max([np.hypot(*qn[b][:2]) + abs(qn[b][2]) * reach(S, b) for b in range(nb)] + [1e-300]); es = max(es, float((d / np.maximum(v, sp_)).max())); gl = L.pair(y, Ub)[0][:3 * nb, 0]; ga = (g @ co)[:3 * nb]; ef.append((gl - ga).reshape(nb, 3)); 
            sp.memo = []
            if len(pts) and n % every == 0:
                i = np.flatnonzero(kn.where(pts, sp.G.seg, sp.G.circ)); uu[i] = f(pts[i])[0, :2].T; ins[i] = True
        if len(pts) and n % every == 0:
            j = np.flatnonzero(~ins & (solid_at(S, pts) < 0)); uu[j] = 0.; us.append(uu); tu.append(t)      # a room at rest
        Rb = np.array([reach(S, b) for b in range(nb)]); sc3 = np.stack([np.ones(nb), np.ones(nb), 1 / Rb], 1) if nb else np.zeros((0, 3)); fm = max(float(np.sqrt(((F * sc3) ** 2).sum(1)).max()) if nb else 0., 1e-300); et = float(np.sqrt(((sum(ef) * sc3) ** 2).sum(1)).max() / fm) if ef and nb else 0.
        q = qn; Qe = np.zeros(ne)
        for f in new: Qe += f.sp.G.Qz @ f.Z[:, 0]
        a = set(z for f in old for z in f.sp.cell); b = set(z for f in new for z in f.sp.cell)
        for k, v in zip(('t', 'pose', 'q', 'F', 'Q', 'K', 'Kw', 'Kd', 'D', 'P', 'vol', 'new', 'gone', 'warn_each', 'least'), (t, X.copy(), q.copy(), F, Qe, *e, float((F * q).sum()), 0., len(b - a) * sp.nt, len(a - b) * sp.nt, float(es > OPT['tell']), min(f.sp.G.least for f in new))): out[k].append(v)
        out['Dr'].append(sum(f.extra for f in new)); out['est'].append((es, et)); old = new; So, qo = S, q.copy()
    o = {k: np.array(v) for k, v in out.items()}; o['F'] = o['F'].reshape(steps, nb, 3); o['pose'] = o['pose'].reshape(steps, nb, 3); o['q'] = o['q'].reshape(steps, nb, 3); o['Q'] = o['Q'].reshape(steps, ne)
    k = len(B); T = [total(CC[i:i + k]) for i in range(0, len(CC), k)]; o.update({a: (float(np.median([z[a] for z in T])) if T else None) for a in ('unknowns', 'matrix', 'solver', 'geo', 'touched', 'setup', 'patches', 'points', 'cells')}); o.update({a: float(np.median([sum(c[a] for c in CC[i:i + k]) for i in range(0, len(CC), k)])) if CC else None for a in ('fill', 'fillwork')})
    o.update(iters=None if (None in true or not true) else float(np.median(true)), hmin=h, how=HOW, warn=o['warn_each'], marks=dict(least=float(o['least'].min()), speed=float(o['est'][:, 0].max()), force=float(o['est'][:, 1].max()), ridge=float(o['Dr'].max())), u=np.array(us, float).reshape(len(us), len(pts), 2), tu=np.array(tu)); return o


def rate_(sc, t):
    return np.array([np.zeros(3) if 'free' in p else np.array(p['v']) + np.array(p['a']) * p['om'] * np.cos(p['om'] * t + p['ph']) for p in sc['paths']]).reshape(-1, 3)
