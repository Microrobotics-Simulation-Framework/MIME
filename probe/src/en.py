"""en.py OUT form=today|second key=value ..: flow at separate places of a body along a line; stationary value J of (2 e:e + alpha |v|^2) for the six unit motions, and T = half the integral of |v|^2.
half= tilt= gap= at= org= dir= j= step= alpha=0,100 ; today: L= beta= top= ; second: reach= frozen=J drop=N (cells taken off the far end of the list) add=N npt= chk=points of a second look"""
import os, sys
os.environ.setdefault('NQ', '7'); os.environ['BODY_R'] = '3.0'; os.environ['CUT'] = '1e-12'; os.environ['LEAN_TRIM'] = '1'
import json, time, resource, math
import numpy as np
a = dict(form='today', half='.45,.6,.4', tilt='0,0,0', gap='.3', at='3.41,3.77', org='-.37,-.21,-.55', dir='.55,-.7,.455', j='0', step='.05', alpha='0', L='1', beta='.5', top='1', reach='1.25', frozen='', drop='0', add='0', npt='7', chk='', ball='')
a.update(q.split('=', 1) for q in sys.argv[2:]); vec = lambda k: np.array([float(x) for x in a[k].split(',')]); hw = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def where(j): s = float(j) * float(a['step']); d = vec('dir'); at = vec('at'); return s, (at[0] + s * d[0], at[1] + s * d[1]), float(a['gap']) + s * d[2]

if a['form'] == 'today':
    import leanm; sys.modules['lean'] = leanm
    import tod, rimrun, mine, ball
    from facemap import FaceMap
    import itertools
    def rig(j):
        s, at, g = where(j); L, be, top = int(a['L']), float(a['beta']), int(a['top']); lo = -4 - vec('org')
        if a['ball']: q = mine.wallplate('th:W:0.5:0'); q.lo, q.hi = lo, lo + 8; r = float(a['ball']); return ball.Ball(q, lo + [at[0], at[1], g + r], r, L, be)
        R = tod.turn(*vec('tilt')); H = vec('half'); k = np.array(list(itertools.product((-1, 1), repeat=3))) * H @ R.T; return tod.Tod(lo + [at[0], at[1], g - k[:, 2].min()], H, R, lo, L, be, top)
    def one(j, al):
        t0 = time.time(); leanm.ALPHA = al; tod.BY.clear(); Y = leanm.LDisc(rig(j)); Y.assemble(); mass = Y.mass; vol = float(sum(l.vol for l in Y.leaves)); n, nl = Y.n, Y.nl
        P = leanm.face_map(Y, FaceMap); d = P.fo.route(Y.net)[0], Y.gm; S = leanm.LSlots(Y); U, H, hit = leanm.loop(S, Y, P, Y.load, d, 60, D0=Y.D0); T = np.zeros((6, 6))
        for c, M, _ in mass: x = np.concatenate([U[c], np.eye(6)]); T += x.T @ M @ x / 2
        return dict(J=np.asarray(H[-1]['E']).tolist(), T=T.tolist(), vol=vol, unknowns=n, cells=nl, ran=len(H) - 1, left=float(np.max(H[-1]['energy'])), kept=int(sum(tod.BY.values())), t=time.time() - t0)
else:
    import geo, mix
    from mix import jit, one_d, Cols, OI
    @jit
    def vrows(X, r, L, F, V, cen, h, sf, se, vb, ve, a_s, a_v, off, D, D0):
        """three rows of curl of every potential, times the root of the point's weight"""
        T = np.zeros((3, 4, 3)); g = np.empty(3)
        for p in range(len(r)):
            for j in range(L.shape[2]):
                for k in range(3): l, m = (k + 1) % 3, (k + 2) % 3; D0[3 * p + k, j] += r[p] * (L[1 + l, m, j, p] - L[1 + m, l, j, p])
            for a in range(len(cen)):
                for d in range(3): one_d(X[p, d], cen[a, d], h, T[d], False)
                ns = a_s[a + 1] - a_s[a]; nv = a_v[a + 1] - a_v[a]
                for i in range(ns + nv):
                    if i < ns: e = se[a_s[a] + i]
                    else: e = ve[a_v[a] + i - ns]
                    m0 = T[0, e[0], 0] * T[1, e[1], 0] * T[2, e[2], 0]; m1 = T[0, e[0], 1] * T[1, e[1], 0] * T[2, e[2], 0]; m2 = T[0, e[0], 0] * T[1, e[1], 1] * T[2, e[2], 0]; m3 = T[0, e[0], 0] * T[1, e[1], 0] * T[2, e[2], 1]
                    for k in range(3):
                        if i < ns: f = F[:, sf[a_s[a] + i], p]; c = off[a] + k * ns + i
                        else: f = V[:, k, vb[a_v[a] + i - ns], p]; c = off[a] + 3 * ns + i - ns
                        g[0] = f[0] * m1 + f[1] * m0; g[1] = f[0] * m2 + f[2] * m0; g[2] = f[0] * m3 + f[3] * m0; l, m = (k + 1) % 3, (k + 2) % 3
                        D[3 * p + l, c] += r[p] * g[m]; D[3 * p + m, c] -= r[p] * g[l]
    AL = [0.]
    class Room(mix.Room):
        def speed(s, X, W, act, o):
            A = s.lv0; C = [Cols(A.keys[i]) for i in act] or [Cols((0,) * len(s.sc.bodies))]; near = {b for i in act for b, c in enumerate(A.keys[i]) if c}; rich = any(c in (1, 2, 4, 5) for i in act for c in A.keys[i]); L, F, V = mix.local(s.sc, X, near, rich); D = np.zeros((3 * len(W), o[-1])); D0 = np.zeros((3 * len(W), s.nm)); cat = lambda n: np.concatenate([getattr(c, n) for c in C]); cen = s.org + s.h * (np.array([A.cells[i] for i in act]).reshape(-1, 3) + .5)
            vrows(X, np.sqrt(W), L, F, V, cen, s.h, cat('sf'), cat('se'), cat('vb'), cat('ve'), np.cumsum([0] + [c.ns for c in C]), np.cumsum([0] + [c.nv for c in C]), o, D, D0); return D, D0
        def strain(s, X, W, act, o):
            D, D0 = mix.Room.strain(s, X, W, act, o)
            if AL[0] and not s.plain: E, E0 = s.speed(X, W, act, o); q = math.sqrt(AL[0]); D, D0 = np.vstack([D, q * E]), np.vstack([D0, q * E0])
            return D, D0
        plain = False
        def twice(s, x, n):
            """T and the strain part of the solved field with n points"""
            A = s.lv0; C = x * A.t[:, None]; T = np.zeros((s.nm, s.nm)); Q = np.zeros((s.nm, s.nm)); s.plain = True
            for act, ids in s.G.items():
                act = [A.ix[c] for c in act if c in A.ix]; o = np.concatenate([[0], np.cumsum(A.m[act])]).astype(int); c = np.concatenate([C[A.off[i]:A.off[i + 1]] for i in act]) if act else np.zeros((0, s.nm))
                for X, W in s.chunks(ids, n, 0):
                    D, D0 = s.speed(X, W, act, o); f = D0 - D @ c; T += f.T @ f / 2
                    if n != s.n: D, D0 = s.strain(X, W, act, o); f = D0 - D @ c; Q += f.T @ f
            s.plain = False; return T, Q
    old = mix.rule_set
    def rule(sc, h, org, cells, near, far=0, reach=1.25, rich=2, win=None):
        k = old(sc, h, org, cells, near, far, reach, rich, win); d = sc.bodies[0].dist(org + h * (np.array(cells) + .5)); on = [i for i in np.argsort(d, kind='stable') if k[i][0] == rich]; n = len(on) - int(a['drop']) + int(a['add']); o = np.argsort(d, kind='stable'); EDGE[:] = [float(d[o[n - 1]]), float(d[o[n]])] if n < len(o) else [float(d[o[-1]]), 1e9]
        pick = set(o[:n].tolist()); return [(rich,) if i in pick else (far,) for i in range(len(cells))]
    EDGE = []; mix.rule_set = rule
    def scene(j): s, at, g = where(j); return geo.ball(g, at) if a['ball'] else geo.plate(g, tuple(vec('tilt')), at, tuple(vec('half')))
    def one(j, al):
        t0 = time.time(); AL[0] = al; sc = scene(j); n = int(a['npt']); R = Room(sc, 1., vec('org'), 0, float(a['reach']), 2, n, 2. if sc.kind == 'turned' else 3., rule_sc=scene(a['frozen']) if a['frozen'] else None, log=lambda *x, **k: None); R.setup(32); F = R.solve(100, log=lambda *x, **k: None); t1 = time.time(); T = R.twice(R.x, n)[0]
        o = dict(J=F.tolist(), T=T.tolist(), vol=R.vol, unknowns=R.lv0.N, cells=len(R.lv0.cells), rich=sum(any(k) for k in R.lv0.keys), edge=list(EDGE), points=R.np, ran=R.ran, left=R.last, work=R.work, store=R.store(), t=t1 - t0, t2=time.time() - t1)
        if a['chk']: T, Q = R.twice(R.x, int(a['chk'])); o.update(T2=T.tolist(), J2=(Q + 2 * al * T).tolist())
        return o
if __name__ == '__main__':
    out = dict(args=a, rows=[]); u = np.append(vec('dir'), [0, 0, 0])
    for j in a['j'].split(','):
        for al in a['alpha'].split(','):
            try: o = one(float(j), float(al))
            except AssertionError as e: o = dict(error=repr(e)[:200])
            o.update(j=float(j), alpha=float(al), hw=hw()); out['rows'].append(o); json.dump(out, open(sys.argv[1], 'w')); print(j, al, {k: v for k, v in o.items() if k not in ('J', 'T', 'store', 'T2', 'J2')}, *['%s %.6f' % (k, u @ np.array(o[k]) @ u) for k in ('J', 'T', 'J2', 'T2') if k in o], flush=True)
