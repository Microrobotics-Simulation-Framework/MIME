"""One solved room in 3-D at rest: true error, usual estimate and upper bound after every conjugate step, for unit motions and for stress loads beside walls.
python plate3.py OUT key=value: gap h n kind (plate, cube, two) warm (move between poses, in cells; 0 none) most tilt"""
import sys, json, time, itertools
import numpy as np, geo, mix, solv, cert
from mix import Cols, local
a = dict(gap='.1', h='1', org='31', n='5', kind='plate', warm='0', most='150', rich='2', reach='1.25', plant='1', poses='3'); a.update(q.split('=', 1) for q in sys.argv[2:]); h = float(a['h']); gap = float(a['gap']); quiet = lambda *x, **k: None; mix.EXTRA = 4; t0 = time.time()


def scene(dx):
    at = (4. + dx, 4. + .4 * dx); return dict(plate=lambda: geo.plate(gap, at=at), cube=lambda: geo.cube(gap, at=at), two=lambda: geo.two(gap, gap, at=at, off=(.3, .2)), turned=lambda: geo.plate(gap, (.3, .2, .1), at=at))[a['kind']]()


class Loads(mix.Room):
    """motions, then stresses held in the fluid: a skin h/4 thick on the room's walls; the space under the body; a smooth one everywhere; a small ball beside the body's edge"""
    def strain(s, X, W, act, o):
        D, D0 = super().strain(X, W, act, o); n = len(W); b = s.sc.bodies[0]; w = np.sqrt(W); P = np.stack([np.sin(X @ np.array(k) + p) for k, p in (((.7, .4, .3), 0.), ((.3, -.8, .5), 1.), ((-.6, .5, .4), 2.), ((.2, .9, -.3), 3.), ((.5, .3, .8), 4.))], 1); wall = np.minimum(X, 8. - X).min(1); c = b.c
        m = [wall < h / 4, (np.abs(X[:, 0] - c[0]) < 1) & (np.abs(X[:, 1] - c[1]) < 1) & (X[:, 2] < c[2] - .1), np.ones(n, bool), np.linalg.norm(X - (c + np.array([1.2, .3, 0])), axis=1) < .3]
        E = np.stack([(P * (w * k)[:, None]).ravel() for k in m], 1); D0[:, -4:] = E; return D, D0


def carry(A, x, B, w, out):
    """coefficients of matrix A's functions written in B's (same cells, same names)"""
    c = x * A.t[:, None]; ti = np.where(B.t > 0, 1 / np.where(B.t > 0, B.t, 1), 0)
    for i, q in enumerate(A.cells):
        j = B.ix.get(q)
        if j is None: continue
        at = Cols(B.keys[j]).at; k = [(u, at[n]) for u, n in enumerate(Cols(A.keys[i]).name) if n in at]; u, v = np.array(k).T; out[B.off[j] + v] += w * c[A.off[i] + u] * ti[B.off[j] + v, None]


def speed(R, x, P):
    """velocities of columns x at points P"""
    A = R.lv0; c = x * A.t[:, None]; out = np.zeros((len(P), x.shape[1], 3)); q = (P - R.org) / h
    for p in range(len(P)):
        act = [A.ix[k] for k in itertools.product(*[range(int(np.floor(v)) - 1, int(np.floor(v)) + 2) for v in q[p]]) if k in A.ix and all(abs(v - i - .5) < .75 for v, i in zip(q[p], k))]; X = P[p:p + 1]
        o = np.concatenate([[0], np.cumsum(A.m[act])]).astype(int); C = [Cols(A.keys[i]) for i in act]; near = {b for i in act for b, k in enumerate(A.keys[i]) if k}; rich = any(k in (1, 2, 4, 5) for i in act for k in A.keys[i]); cc = np.concatenate([c[A.off[i]:A.off[i + 1]] for i in act]); cat = lambda m: np.concatenate([getattr(z, m) for z in C]); cen = R.org + h * (np.array([A.cells[i] for i in act]).reshape(-1, 3) + .5)
        _, F, V = local(R.sc, X, near, rich, None); D = np.zeros((1, x.shape[1], 3, 3)); solv.fields(X, F, V, cen, h, cat('sf'), cat('se'), cat('vb'), cat('ve'), np.cumsum([0] + [z.ns for z in C]), np.cumsum([0] + [z.nv for z in C]), o, cc, D); out[p] = np.stack([D[0, :, (k + 1) % 3, (k + 2) % 3] - D[0, :, (k + 2) % 3, (k + 1) % 3] for k in range(3)], -1)
    return out


def probe_load(A, rng):
    b = np.zeros((A.N, 1))
    for i in range(len(A.cells)): b[A.off[i]:A.off[i + 1], 0] = np.linalg.cholesky(A.B(i, 0)) @ rng.standard_normal(A.m[i])
    return b


org = (np.random.default_rng(int(a['org'])).random(3) - 1) * h; de = float(a['warm']) * h; old = []; res = dict(args=a, runs=[]); TOL = [10. ** -k for k in range(1, 10)]
for step, dx in list(enumerate([-2 * de, -de, 0.] if de else [0.]))[-int(a['poses']):]:
    R = Loads(scene(dx), h, org, 0, float(a['reach']), int(a['rich']), int(a['n']), 3.); solv.ready(R); A = R.lv0; nm = R.nm; rng = np.random.default_rng(7); print('asm', A.N, 'sec %.0f' % (time.time() - t0), flush=True)
    own = [set(g.tolist()) for g, *_ in A.pt]; nb = {}; Nt = 0
    for i in range(len(A.cells)): nb[i] = {int(j) for o in range(14) for j in (A.nbr[i, o], A.rev[i, o] if o else -1) if j >= 0} | {i}
    at = [[] for _ in A.cells]
    for k, g in enumerate(own):
        for c in g: at[c].append(k)
    for g in own: Nt = max(Nt, len({k for c in g for j in nb[c] for k in at[j]}))
    b = np.hstack([A.b, *[probe_load(A, rng) for _ in range(4)]]); L0 = np.r_[np.diag(R.e0), np.zeros(4)]; starts = [('zero', np.zeros((A.N, nm)))]
    if old:
        for name, cs in (('last', (1.,)), ('line', (2., -1.)))[:len(old)]:
            x0 = np.zeros((A.N, nm))
            for c, (B, x) in zip(cs, old): carry(B, x, A, c, x0)
            starts.append((name, x0))
    lowm = None; ref = None; J = None
    for name, x0 in starts:
        x = np.hstack([x0, np.zeros((A.N, 4))]) if name == 'zero' else x0.copy(); n = x.shape[1]; r = b[:, :n] - A.apply(x); r = np.ascontiguousarray(r); e0 = cert.dot(x, -b[:, :n] - r); J0 = L0[:n] + e0; low = cert.Low(float(Nt) ** 2, 1e-6); four = cert.Many(range(4), float(Nt) ** 2, .05); keep = {}; z = R.cycle(r); p = z.copy(); rz = cert.dot(r, z); G = []; RN = []; AL = []; BE = []; M = []; M4 = []; snap = {}; Jk = J0.copy()
        for it in range(1, int(a['most']) + 1):
            Kp = A.apply(p); al = rz / cert.dot(p, Kp); x += al * p; r -= al * Kp; g = al * rz; Jk = Jk - g; z = R.cycle(r); rn = cert.dot(r, z); be = rn / rz; p = z + be * p; rz = rn; G.append(g); RN.append(rn); AL.append(al); BE.append(be)
            if name == 'zero':
                low.add(al[nm], be[nm], rn[nm]); M.append(low.m); [four.add(k, al[nm + k], be[nm + k], rn[nm + k]) for k in range(4)]; M4.append(four.m)
                if it in (4, 8, 16, 32, 64): keep[it] = x[:, nm].copy()
            e = np.sqrt(np.abs(g[:nm]) / np.abs(Jk[:nm]))
            for k in range(nm):
                for t in TOL:
                    if e[k] < t and (k, t) not in snap: snap[k, t] = (it, x[:, k].copy())
            if (np.sqrt(np.abs(rn[:nm]) / np.abs(Jk[:nm])) < 1e-10).all() and (name[:4] != 'zero' or it > 1.5 * [i for i, q in enumerate(G) if (np.sqrt(np.abs(q[:nm]) / np.abs(Jk[:nm])) < 1e-9).all()][0]): break
        G = np.array(G); RN = np.array(RN); al, be = np.array(AL), np.array(BE); T = np.cumsum(G[::-1], 0)[::-1]; T = np.vstack([T[1:], 0 * T[:1]]) + 0.; J = Jk[:nm]; X = x[:, :nm]
        if name == 'zero': ref = X.copy(); mm = np.array(M); m4 = np.array(M4)
        o = dict(step=step, start=name, N=A.N, Nt=Nt, J=J.tolist(), J0=J0[:nm].tolist(), gain=G[:, :nm].tolist(), true=T[:, :nm].tolist(), rn=RN[:, :nm].tolist(), snaps=[])
        o['bound'] = [[cert.radau(al[:i + 1, k], be[:i + 1, k], RN[i, k], mm[min(i, len(mm) - 1)]) for k in range(nm)] for i in range(len(G))]
        o['bound4'] = [[cert.radau(al[:i + 1, k], be[:i + 1, k], RN[i, k], m4[min(i, len(m4) - 1)]) for k in range(nm)] for i in range(len(G))]
        if name == 'zero': rt = low.ritz(); o.update(low=M, low4=M4, ritz=rt[:8].tolist(), top=float(rt[-1])); RF = R.e0[:6, :6] - A.b[:, :6].T @ ref[:, :6]; o['R'] = RF.tolist()
        if step == (2 if de else 0) and name[:5] != 'plant':
            rg = np.random.default_rng(3); P = rg.random((3000, 3)) * 7.98 + .01; P[:1500] = (P[:1500] - 4) * .4 + np.array([4, 4, 1.6]); ok = np.all([bd.dist(P) > 1e-3 for bd in R.sc.bodies], 0); P = P[ok][:500]; U0 = speed(R, ref[:, :6], P)
            for t in TOL:
                K = [snap.get((k, t)) for k in range(nm)]
                if any(q is None for q in K): continue
                Y = np.stack([q[1] for q in K], 1); d = Y - ref; F = -A.b[:, :6].T @ d[:, :6]; s_ = np.sqrt(np.diag(RF)); rr = A.b - A.apply(Y); Fc = F - Y[:, :6].T @ rr[:, :6]; U = speed(R, d[:, :6], P); en = np.sqrt(np.abs(cert.dot(d, A.apply(d))) / J)
                o['snaps'].append(dict(tol=t, it=[q[0] for q in K], energy=en.tolist(), F=float(np.abs(F / np.outer(s_, s_)).max()), Fdiag=float(np.abs(np.diag(F) / s_ ** 2).max()), Fc=float(np.abs(Fc / np.outer(s_, s_)).max()), umax=(np.linalg.norm(U, axis=2).max(0) / np.linalg.norm(U0, axis=2).max(0)).tolist()))
        res['runs'].append(o); res['sec'] = time.time() - t0; res['peak'] = mix.peak(); json.dump(res, open(sys.argv[1], 'w')); print(step, name, 'ran', len(G), 'sec %.0f' % (time.time() - t0), flush=True)
        if name == 'zero': print(' ritz', rt[:3], 'low', low.m, four.m, 'touch', Nt, flush=True)
        if name == 'zero' and step == (2 if de else 0) and a['plant'] == '1':
            for k, y in keep.items():
                e = y - x[:, nm]; e = e / np.sqrt(e @ A.apply(e[:, None])[:, 0]); starts.append(('plant%d' % k, ref + .01 * np.sqrt(J)[None] * e[:, None]))
    old = [(A, ref)] + old[:1]
    if len(old) > 1 or de: A.K = None if step == 2 else A.K
    for l in R.all if hasattr(R, 'all') else []: l.__dict__.pop('pt', None)
