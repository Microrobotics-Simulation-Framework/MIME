"""python runm.py NAMES VARIANTS : rest flow of each scene by each variant; one file a pair. A variant is words joined by +:
base; hA (coarse cell); rN (ridge 1e-N); noiseN (planted rounding 1e-N of the triangles); pts (more points); ell, pan (length, panel of the wall functions); rich (one degree more for all but the plain functions);
mouth[A] (extra cells at corners down to A gaps); away (as many, elsewhere); hold (wall numbers taken from a finer run); energy (difference against a finer run by distance); steps (iterative solver, answer after each step)"""
import sys, time, json, re, resource, traceback, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
import zpot, zpot_kern as kn, zpot_space as pot, mouth
from zpot_space import OPT, direct
from scn import *
KEEP = dict(OPT)
KQ = ' k0 kX0 kY0 kT0 kTX0 kTY0 q0 qX0 qY0'; B9 = ' b0 bX0 bY0 bT0 bXX0 bXY0 bYY0 bTX0 bTY0'
LIST = dict(anga='w2 wX1 wY1' + B9 + KQ, angb='w2 wX0 wY0' + B9 + KQ,                         # all nine angle shapes, one number a cell each
            angc='b2 bX1 bY1 bT0 bXX0 bXY0 bYY0 bTX0 bTY0 g0 gX0 gY0 w0' + KQ,                # control: the same five shapes added to the unchanged list
            dama='b0 bX0 bY0 bT0 e2 eX1 eY1 d0 dX0 dY0 w0' + KQ,                             # the nine damped by 1 / (1 + (h K)^2) instead of left out
            damb='e2 eX0 eY0 d0 dX0 dY0' + B9 + KQ,                                          # both
            tame='w2 wX1 wY1 b0 bX0 bY0 bT0 k0 kX0 kY0 kT0 kTX0 kTY0 q0 qX0 qY0',           # none of the 9 that grow like (distance from a mouth) x angle
            thin='b2 bX1 bY1 g0 gX0 gY0 w0 k0')                                              # control: 9 others left out
RICH = 'b2 bX2 bY2 bT1 g1 gX1 gY1 w1 k1 kX1 kY1 kT1 kTX1 kTY1 q1 qX1 qY1'


def acts(sc, G): nb, ne = nbody(sc), nend(sc); B = set(G.bod.tolist()); return [k for k in range(3 * nb + ne) if (k >= 3 * nb and k - 3 * nb in G.has) or (k < 3 * nb and k // 3 in B)]


def options(w):
    OPT.clear(); OPT.update(KEEP); o = dict(h=1., extra=None, noise=0., hold=False, energy=False, steps=False)
    for q in w.split('+'):
        a, v = re.match(r'([a-z]+)([\d.]*)$', q).groups(); v = float(v) if v else None
        if a == 'h': o['h'] = v
        elif a == 'r': OPT['ridge'] = 10. ** -v
        elif a == 'noise': o['noise'] = 10. ** -v
        elif a == 'pts': OPT.update(nq=14, nqo=10, nlow=9, small=.01)
        elif a in ('ell', 'pan'): OPT[a] = v
        elif a == 'rich': OPT['set'] = RICH
        elif a in LIST: OPT['set'] = LIST[a]
        elif a in ('mouth', 'away'): o['extra'] = (a, v or 1.)
        elif a in ('hold', 'energy', 'steps'): o[a] = True
        else: assert a == 'base', a
    return o


def maker(o, sc, X):
    if not o['extra']: return None
    kind, last = o['extra']; h = o['h']
    def f(G):
        c = G.corn
        if kind == 'away':                         # the same gaps written at places of the room far from every narrow corner
            n = c[c[:, 2] < h]; far = X[np.min([np.hypot(*(X - p[:2]).T) for p in n], 0) > .7]; far = far[kn.where(far, G.seg, G.circ)]; c = np.column_stack([far[np.random.default_rng(1).permutation(len(far))[:len(n)]], n[:, 2][:len(far)]])
        return mouth.plan(c, np.array(sc['off']), h, last)
    return f


def run(sc, w, X, n):
    o = options(w); nb, ne = nbody(sc), nend(sc); m = 3 * nb + ne; b_ = bare(sc); S = placed(b_, pose(b_, 0.)); h = o['h']; u = np.zeros((m, len(X), 2)); du = u.copy(); R = np.zeros((m, m)); Es = np.zeros(m); C = {}; extra = {}; out = []
    for bit, _ in zpot.alive_bits(b_):
        s = mouth.Space(b_, bit, S, h, sc['off'], extra=maker(o, sc, X[:n]), noise=o['noise']); A = s.level(); G = s.G; U = np.vstack([np.hstack([np.eye(3 * nb), np.zeros((3 * nb, ne))])]); b = np.zeros((A.n, m)); k = A.nc * A.nt
        for e in range(ne): b[k:, 3 * nb + e] = G.Qz[e] / A.dz
        act = acts(b_, G); Y = np.zeros((A.n, m))
        if o['hold']:
            OPT.clear(); OPT.update(KEEP); f = mouth.Space(b_, bit, S, .5, sc['off'], extra=lambda G: mouth.plan(G.corn, np.array(sc['off']), .5)); B = f.level(); bb = np.zeros((B.n, m))
            for e in range(ne): bb[B.nc * B.nt:, 3 * nb + e] = G.Qz[e] / B.dz
            Z = direct(B, U[:, act], bb[:, act])[B.nc * B.nt:] / B.dz[:, None]; x = np.zeros((A.n, len(act))); x[k:] = Z * A.dz[:, None]; lu = sla.splu((A.S[:k, :k] + 1e-14 * sp.eye(k)).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True))
            for _ in range(4): x[:k] += lu.solve((b[:, act] + A.resid(x, U[:, act]))[:k])
            Y[:, act] = x
        else: Y[:, act] = direct(A, U[:, act], b[:, act])
        if not hasattr(A, 'solve'): A.factor()
        last = Y[:, act] * 0 + A.solve(b[:, act] + A.resid(Y[:, act], U[:, act])); C['fix'] = max(C.get('fix', 0), float(np.sqrt(np.einsum('ij,ij->j', last, A.S @ last)).max()))      # what one more correction would change, energy norm
        g, _ = A.pair(Y, U); z = Y[k:] / A.dz[:, None]; r = np.vstack([g, G.Qz @ z]); D = sum((lambda f: f.T @ f)(a @ Y[ix] + T @ U) for a, T, ix in zip(A.R, A.T, A.ix)); r[:3 * nb, :3 * nb] = D[:3 * nb, :3 * nb]; r[3 * nb:, 3 * nb:] = D[3 * nb:, 3 * nb:]; R += r
        F = mouth.Field(s, A, Y, U); i = np.flatnonzero(kn.where(X, G.seg, G.circ)); u[:, i] = np.moveaxis(F(X[i])[:, :2], 1, 2)
        if OPT['set'] == 'S8':                    # the form's own second answer, 16 of 26 functions
            q = pot.sub_terms('S8', 'A16'); nt = s.nt; col = lambda c, W: np.concatenate([a * nt + q for a in range(c)] + [np.arange(c * nt, W)]); L = pot.Level(s.cell, [(None, None, c, pot.tri(T[:, col(len(c), T.shape[1])])) for _, _, c, T in s.box], len(q), s.nz); bl = np.zeros((L.n, m)); bl[L.nc * L.nt:] = b[k:] * A.dz[:, None] / L.dz[:, None]
            V = np.zeros((L.n, m)); V[:, act] = direct(L, U[:, act], bl[:, act]); E = sum(((a @ V[ix] + T @ U) ** 2).sum(0) for a, T, ix in zip(L.R, L.T, L.ix)); Es += E - np.diag(D) * 1.
            d = mouth.Field.__new__(mouth.Field); d.sp = s; d.X = -F.X; d.X[:, q] += np.einsum('zij,zjk->zik', L.B, V[:L.nc * L.nt].reshape(L.nc, L.nt, -1)); d.Z = V[L.nc * L.nt:] / L.dz[:, None] - F.Z; d.U = U * 0; du[:, i] = np.moveaxis(d(X[i])[:, :2], 1, 2)
        c = fill(A.S); c.update(n=A.n, points=s.np, work=s.work, cells=s.nc if hasattr(s, 'nc') else len(s.cell), added=len(s.small), levels=s.maxl, nnz=int(A.S.nnz), tri=int(sum(a.size for a in A.R)))
        for a, v in c.items(): C[a] = C.get(a, 0) + v
        if o['energy']: out.append(energy(sc, b_, bit, S, F, U, act, h))
        if o['steps']: out.append(trace(b_, bit, S, h, sc, U, b, act, X, n, i))
    return u, du, R, Es, C, out


def energy(sc, b_, bit, S, F, U, act, h):
    """energy of (this answer - a much finer one) and of the finer one, by distance from the nearest corner with a gap under .05"""
    OPT.clear(); OPT.update(KEEP); s = mouth.Space(b_, bit, S, h / 2, sc['off'], extra=lambda G: mouth.plan(G.corn, np.array(sc['off']), h / 2)); A = s.level(); G = s.G; bb = np.zeros((A.n, U.shape[1])); nb = nbody(b_); Y = bb * 0
    for e in range(nend(b_)): bb[A.nc * A.nt:, 3 * nb + e] = G.Qz[e] / A.dz
    Y[:, act] = direct(A, U[:, act], bb[:, act]); f = mouth.Field(s, A, Y, U); q = h / 8; lo = np.floor((G.lo - s.off) / q + 1e-9).astype(int); hi = np.ceil((G.hi - s.off) / q - 1e-9).astype(int); P = []
    for i in range(lo[0], hi[0]):
        for j in range(lo[1], hi[1]): x0 = s.off + q * np.array([i, j]); P.append(kn.fill_box(x0[0], x0[1], q, G.seg, G.wall, G.nbr, G.circ, G.corn, G.segT, G.circT, 1., 1., .02, 1e-7, 40, *pot.GL, 8, 6, 5, 1., q))
    P = np.vstack([p for p in P if len(p)]); c = G.corn[G.corn[:, 2] < .05]; g = G.least; rad = np.min([np.hypot(*(P[:, :2] - p[:2]).T) for p in c], 0) if len(c) else np.full(len(P), 9.); edge = [0, g, 3 * g, 10 * g, .1, .25, .5, 1., 99.]; edge = np.maximum.accumulate(edge); k = np.searchsorted(edge, rad, side='right') - 1; o = np.zeros((2, U.shape[1], len(edge) - 1))
    for a in range(0, len(P), 20000):
        p = P[a:a + 20000]; v = f(p[:, :2])[:, 2:]; e = F(p[:, :2])[:, 2:] - v
        for t, y in enumerate((e, v)):
            for m in range(U.shape[1]): o[t, m] += np.bincount(k[a:a + 20000], (y[m] ** 2).sum(0) * p[:, 2], len(edge) - 1)
    return dict(edge=np.array(edge).tolist(), diff=o[0].tolist(), true=o[1].tolist())


def trace(b_, bit, S, h, sc, U, b, act, X, n, i, mx=40):
    """the iterative solver of the form on the unchanged cells: after each step the energy left, the size of the step and the largest error of a unit square's mean velocity against the exact solution"""
    s = pot.Space(b_, bit, S, h, sc['off']); sv = pot.Solver(s); A = sv.A; bb = np.zeros((A.n, U.shape[1])); nb = nbody(b_)
    for e in range(nend(b_)): bb[A.nc * A.nt:, 3 * nb + e] = s.G.Qz[e] / A.dz
    T = np.zeros((A.n, U.shape[1])); T[:, act] = direct(A, U[:, act], bb[:, act]); _, E = A.pair(T, U); ii = i[i < n]; q = np.floor((X[ii] - s.off) / h).astype(int); key, ix = np.unique(q, axis=0, return_inverse=True); ix = ix.ravel(); N = np.bincount(ix); O = []
    for m in act:
        u = U[:, m:m + 1]; x = np.zeros(A.n); r = bb[:, m] + A.resid(x[:, None], u)[:, 0]; e2 = 0.; L = []; keep = []
        for it in range(1, mx + 1):
            z = sv.cycle(r); rn = r @ z; p = z if it == 1 else z + rn / rz * p; rz = rn; y = A.apply(p); al = rn / (p @ y); x = x + al * p; r = r - al * y; st = al * rn; e2 += st; d = x - T[:, m]; L.append([st, e2, float(d @ A.apply(d))]); keep.append(d)
            if it % 8 == 0: r = bb[:, m] + A.resid(x[:, None], u)[:, 0]
            if st < 1e-20 * e2: break
        f = pot_field(s, A, np.array(keep).T); v = f(X[ii])[:, :2]; w = np.array([[np.bincount(ix, c, len(N)) / N for c in a] for a in v]); w = np.hypot(w[:, 0], w[:, 1])[:, N >= 5].max(1); O.append(dict(m=m, E=float(E[m]), step=np.array(L).tolist(), speed=w.tolist()))
    return O


def pot_field(s, A, X): return zpot.Field(s, A, X, np.zeros((3 * len(s.G.cen), X.shape[1])))


if __name__ == '__main__':
    for a in sys.argv[1].split(','):
        sc = get(a); X, q = places(sc); n = len(q); s = Sum(q)
        for w in sys.argv[2].split(','):
            t = time.time()
            try:
                u, du, R, Es, C, out = run(sc, w, X, n); store('m_%s_%s' % (a, w), key=s.key, n=s.n, sum=s(u[:, :n]), film=u[:, n:], dsqs=s.sq(du[:, :n]), dsums=s(du[:, :n]), X=X[n:], R=R, Es=Es, cost=json.dumps(C), out=json.dumps(out)); print(a, w, 'ok', C, 'sec %.0f' % (time.time() - t), 'peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)
            except Exception: print('ERROR', a, w, traceback.format_exc()[-600:], flush=True)
