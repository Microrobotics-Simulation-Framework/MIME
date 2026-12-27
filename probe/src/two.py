"""Plane marches of the curl form with many solver stops side by side on the same matrices.
python two.py OUT key=value   scene=.. h=.. s=(density/step) dt=.. steps=.. vars=kind:tol:start,..  start 0 zero, 1 last, 2 line, 3 quadratic
Variant 0 is always the exact march. free=1: the first body moves freely, one variant only."""
import sys, json, time, math
import numpy as np
import zpot_kern as kn, zpot_space as ps, cert
from zpot import Field, alive_bits, rate_, reach
from iface import placed, pose, rate, solid_at, rigid, nbody, box, disc, wall, rect, scene, points, area

Q = lambda **k: k
def scenes(name, rho, dt, N, travel, h):
    L = 6.; W = wall(rect(0, 0, L, L)); T = max(dt * N, 1e-300); V = travel / T; w = 2 * math.pi / T
    if name == 'box': return scene(name, '', W, [box((2.2, 2.6), 1.5, .8, .3)], [Q(v=[V, .35 * V, .5 * V], a=[.15, .0, .0], om=w, ph=.3)], rho)
    if name == 'slide1': return scene(name, '', W, [disc((2.2, .6), .5)], [Q(v=[V, 0, -V], a=[.15, 0., 0.], om=w, ph=.3)], rho)
    if name == 'slide2': return scene(name, '', W, [disc((2.2, .51), .5)], [Q(v=[V, 0, -V], a=[.15, 0., 0.], om=w, ph=.3)], rho)
    if name == 'plate2': return scene(name, '', W, [box((2.4, .21), 2., .4)], [Q(v=[V, 0, 0], a=[.15, 0., 0.], om=w, ph=.3)], rho)
    if name == 'press': return scene(name, '', W, [box((2.4, .5), 2., .4)], [Q(v=[.1 * V, -.25 * V, 0], a=[.0, .0, .0], om=w, ph=.3)], rho)
    if name == 'pair': return scene(name, '', W, [box((2.2, 2.6), 1.5, .8, .3), disc((2.4, 3.75), .45), disc((4.2, 2.), .5)], [Q(v=[V, 0, 0], a=[.1, 0, 0], om=w), Q(v=[-V, 0, 0], a=[0, 0, .2], om=w), Q(v=[0, .5 * V, V])], rho)
    if name == 'free':
        c = [box((2.2, 2.6), 1.5, .8, .3)]; m = 1.2 * 2 * rho; return scene(name, '', W, c, [dict(free=dict(mass=m, inertia=m * (1.5 ** 2 + .8 ** 2) / 12, load=[1., .4, .3]))], rho)
    raise ValueError(name)


def raw(A, X): n = A.nc * A.nt; return np.einsum('zij,zjk->zik', A.B, X[:n].reshape(A.nc, A.nt, -1)), X[n:] / A.dz[:, None]


def bring(A, cells, hist, start, k):
    """start for column k from older fields (newest first), in the functions of the new pose; cells without a past start at zero"""
    c = {1: (1.,), 2: (2., -1.), 3: (3., -3., 1.)}[min(start, len(hist))] if hist and start else (); n = A.nc * A.nt; x = np.zeros(A.n)
    for w, f in zip(c, hist):
        for z, y in enumerate(cells):
            j = f.ix.get(y)
            if j is not None: x[z * A.nt:(z + 1) * A.nt] += w * (A.Bi[z] @ f.X[j][:, k])
        x[n:] += w * f.Z[:, k] * A.dz
    return x


def main():
    out = sys.argv[1]; a = dict(scene='box', h='1', s='0', dt='.01', steps='64', travel='1.', vars='u:1e-2:0,u:1e-3:0', off='.21,.37', dual='1', probes='4', free='0'); a.update(q.split('=', 1) for q in sys.argv[2:])
    h = float(a['h']); dt = float(a['dt']); N = int(a['steps']); rho = float(a['s']) * dt; sc = scenes(a['scene'], rho, dt, N, float(a['travel']), h); off = tuple(h * float(x) for x in a['off'].split(',')); V = [('n', None, 0)] + [(q[0], float(q[1]), int(q[2])) for q in (v.split(':') for v in a['vars'].split(',') if v)]
    nb = nbody(sc); fr = a['scene'] == 'free'; K = len(V); (bit, _), = alive_bits(sc); pts = points(dict(sc, solids=[]), n=4)[0]; rows = []; t0 = time.time(); rng = np.random.default_rng(5)
    if fr: V = V[1:]; K = 1; ex = V[0][0] == 'n'; V = V if not ex else [('n', None, 0)]
    X = pose(sc, 0.); q = np.zeros((nb, 3)) if fr else rate_(sc, 0.); S = placed(sc, X)
    sp = ps.Space(sc, bit, S, h, off); A = sp.level(); U = np.repeat(q.reshape(-1, 1), K, 1); hist = [Field(sp, A, ps.direct(A, U), U)]; dh = None; So, qo = S, q.copy()
    for n in range(1, N + 1):
        t = n * dt; r = rate_(sc, t); Y = pose(sc, t)
        if fr: Y = X + dt * q
        X = Y; S = placed(sc, X); refs = {z['body']: z['ref'] for z in S}
        def w(P, f=hist[0]):
            o = np.zeros((len(P), 2, K)); G = f.sp.G; inn = kn.where(P, G.seg, G.circ); v = f(P[inn]); o[inn, 0] = v[:, 0].T; o[inn, 1] = v[:, 1].T; j = np.flatnonzero(~inn)
            if len(j):
                s_ = solid_at(So, P[j])
                for i in np.unique(s_[s_ >= 0]): o[j[s_ == i]] = rigid(P[j[s_ == i]], So[i]['ref'], qo[So[i]['body']])[:, :, None]
            return o
        sp = ps.Space(sc, bit, S, h, off, rho_dt=float(a['s']), old=w); sv = ps.Solver(sp); A = sv.A; m = 3 * nb
        # columns: K marches, then unit motions (duals), then the probe
        np_ = int(a['probes']); U = np.zeros((m + K, K + m + np_)); U[m:, :K] = np.eye(K); U[:m, K:K + m] = np.eye(m)
        if not fr: U[:m, :K] = r.reshape(-1, 1)
        x = np.zeros((A.n, K + m + np_))
        for k in range(K): x[:, k] = bring(A, sp.cell, hist, V[k][2], k)
        if dh is not None:
            for k in range(m): x[:, K + k] = bring(A, sp.cell, [dh], 1, k)
        R = A.resid(x, U); J0 = A.pair(x, U)[1]; pr = list(range(K + m, K + m + np_)); R[:, pr] = rng.standard_normal((A.n, np_)); R[A.nc * A.nt:, pr] = 0; Nt = touch(sv.L[0]); C = float(Nt) ** 2
        ref = ps.direct(A, U[:, :K + m]); assert np.isfinite(ref).all(); Jt = A.pair(ref, U[:, :K + m])[1]; dtol = 1e-2 if fr else 3e-2
        rules = [v[:2] for v in V] + [('u', dtol if (a['dual'] == '1' or fr) else None)] * m + [('n', 1 if any(v[0] == 'c' for v in V) or n % 16 == 1 else None)] * np_
        Xs, Rs, H, low = cert.pcg(A.apply, sv.cycle, x, R, np.r_[J0[:K + m], np.ones(np_)], rules, probes=pr if np_ and rules[-1][1] else (), C=C)
        if V[0][0] == 'n': Xs[:, 0] = ref[:, 0]
        Rs = A.resid(Xs, U); g, Je = A.pair(Xs[:, :K], U[:, :K]); F = g[:m]; Fc = F + -(Xs[:, K:K + m].T @ Rs[:, :K]); D = Xs[:, :K + m] - ref; en = np.sqrt(np.maximum(cert.dot(D, A.apply(D)), 0) / Jt)
        if fr:                                     # velocity from the flow: unit answers with the same stop
            gu, _ = A.pair(Xs[:, 1:4], U[:, 1:4]); Rm = gu[:3]; Rm = .5 * (Rm + Rm.T); f = sc['paths'][0]['free']; M = np.diag([f['mass'], f['mass'], f['inertia']]) / dt; qn = np.linalg.solve(Rm + M, np.array(f['load']) + M @ q[0] - F[:, 0])
            z = np.hstack([Xs[:, :1] + Xs[:, 1:4] @ qn[:, None]]); q = qn[None]; Uf = np.zeros((m + K, 1)); Uf[:3, 0] = qn; Uf[3] = 1; Ff = (F[:, 0] + Rm @ qn); f_ = Field(sp, A, z, Uf[:m])
        else: q = r; f_ = Field(sp, A, Xs[:, :K], U[:m, :K]); Ff = None
        dh = Field(sp, A, Xs[:, K:K + m], U[:m, K:K + m]); ins = kn.where(pts, sp.G.seg, sp.G.circ); u = f_(pts[ins])[:, :2]; um = max(np.abs(r).max(), np.abs(q).max(), 1e-300)
        d = np.sqrt(((u - u[:1]) ** 2).sum(1)); its = [H[k]['it'] for k in range(K)]
        ro = dict(n=n, it=its, itd=[H[K + k]['it'] for k in range(m)], F=(F if Ff is None else Ff[:, None]).T.tolist(), Fc=Fc.T.tolist(), J=Jt[:K].tolist(), Jd=Jt[K:].tolist(), en=en[:K].tolist(), e0=np.sqrt(np.maximum(J0[:K] - Jt[:K], 0) / Jt[:K]).tolist(), est=[H[k].get('est', 0) for k in range(K)], umax=(d.max(1) / um).tolist(), urms=(np.sqrt((d ** 2).mean(1)) / um).tolist(), un=A.n, Nt=Nt)
        if fr: ro.update(q=q.tolist(), pose=X.tolist())
        if low: l_ = low.L[pr[0]]; rt = l_.ritz(); ro.update(low=low.m, ritz=float(rt[0]), top=float(rt[-1]), itp=len(l_.al))
        rows.append(ro); hist = ([f_] + hist)[:3]; So, qo = S, q.copy(); json.dump(dict(args=a, vars=V, rows=rows, sec=time.time() - t0), open(out, 'w'))
        if n in (1, 2) or n % 16 == 0: print(n, 'unknowns', A.n, 'steps', its, 'dual', ro['itd'], 'low', ro.get('low'), 'ritz', ro.get('ritz'), 'sec %.0f' % (time.time() - t0), flush=True)


def touch(l):
    """largest number of patches (itself counted) whose cells meet the reach of one patch"""
    nt = l.nt; own = [set((e[::nt] // nt).tolist()) for e, *_ in l.pat]; rea = [set((q[q < l.nc * nt] // nt).tolist()) for _, _, q, _ in l.pat]; return max(sum(1 for o in own if o & r) for r in rea)


if __name__ == '__main__': main()
