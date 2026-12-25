"""sealed wall thinner than a cell: a block moves left of it, a block is held right of it; leak = force on the held block over the mover's.
args: seeds(a-b) out forms    ('x/s' = form x with the split; suffix 1 = one function a leaf-face beside the split)"""
import sys, json, time, numpy as np
from bf import *
from film import forces, spectral

T = [0.7, 0.3, 1e-2, 1e-4, 1e-6]


def liftops_nodal(S, psis):
    from film import liftops
    def mk(psi):
        def f(S, e, Z, ix, x, y):
            M = S.M; n = S.p.leaf[e]; h = M.hc[n]; ps = (M.T[n] @ psi[M.Tid[n]]).reshape(3, 3); NX, DX = q2(x / h); NY, DY = q2(y / h)
            return np.einsum('ij,jk,ik->i', NY, ps, NX), np.einsum('ij,jk,ik->i', NY, ps, DX) / h, np.einsum('ij,jk,ik->i', DY, ps, NX) / h
        return f
    return liftops(S, [mk(p) for p in psis])


def scene(seed, H=1.0):
    rg = np.random.default_rng(5000 + seed); t = T[seed % 5] * rg.uniform(0.7, 1.3); th = np.radians(rg.uniform(-9, 9)); th += np.sign(th) * 0.002; x = 7 + rg.uniform(-0.35, 0.35); s = int(round(1 / H))
    reg = [(), ((6, 3, 8, 5),)][(seed // 5) % 2]; me = Mesh(14 * s, 8 * s, [tuple(v * s for v in r) for r in reg], H); hw = H / 2 if reg else H; t *= hw
    # the wall: a strip through the whole box; blocks: turned squares
    n = np.array([np.cos(th), np.sin(th)]); q = np.array([-n[1], n[0]]); N = np.array([n, -n, q, -q]); c = np.array([x, 4.0]); W = (-(N @ c) - np.array([t / 2, t / 2, 50, 50]), N)
    sq = np.pi / 2 * np.arange(4)
    A = polybody((3.4 + rg.uniform(-.1, .1), 4 + rg.uniform(-.3, .3)), sq + rg.uniform(0.1, 1.4), np.full(4, 0.75)); B = polybody((10.5 + rg.uniform(-.1, .1), 4 + rg.uniform(-.3, .3)), sq + rg.uniform(0.1, 1.4), np.full(4, 0.75))
    X, Y = me.xy[:, 0] * me.q, me.xy[:, 1] * me.q
    g = lambda v, a, b: np.clip(np.minimum(v - a, b - v), 0, 1); sm = lambda r: r * (2 - r)
    l1 = sm(g(X, 1, 6)) * sm(g(Y, 1, 7)); l2 = sm(g(X, 8, 13)) * sm(g(Y, 1, 7)); ph = rg.uniform(0, 2 * np.pi)
    return me, [A, W, B], (l1, l2), np.array([np.cos(ph), np.sin(ph)]), dict(seed=seed, t=t / hw, tilt=th, x=x, levels=bool(reg), H=H)


if __name__ == '__main__':
    a, b = map(int, sys.argv[1].split('-')); forms = sys.argv[3].split(','); H = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; Q = Quad(8)
    with open(sys.argv[2], 'w') as out:
        for seed in range(a, b):
            me, B, L, U, r = scene(seed, H); t0 = time.time(); cache = {}
            for fm in forms:
                S = Sys.__new__(Sys); me.anylift = True; p = Pose(me, B, 1.0, fm.split('/')[0], split='/' in fm); S.__init__(p, Q, cache)
                f, v, lam = forces(S, liftops_nodal(S, L), [U, 0 * U]); F1 = np.linalg.norm(f[0]); q = r[fm] = dict(leak=float(np.linalg.norm(f[1]) / F1), drag=float(-f[0] @ U), nk=S.nk, res=S.res, nb=p.nb, reg=int(len(np.unique(p.region[p.wet]))))
                if H == 1.0:
                    d = S.K.diagonal(); k = np.where((d > 0) & S.ok)[0]; sc = 1 / np.sqrt(d[k]); K = S.K[k][:, k].toarray() * sc[:, None] * sc[None]; q['leig'] = float(np.linalg.eigvalsh(K)[0])
            r['sec'] = time.time() - t0; out.write(json.dumps(r) + '\n'); out.flush()
            print(seed, 't/h %.1e tilt %.3f lev %d' % (r['t'], r['tilt'], r['levels']), ' | '.join('%s leak %.1e drag %.6f nk %d reg %d res %.0e eig %.0e' % (f, r[f]['leak'], r[f]['drag'], r[f]['nk'], r[f]['reg'], r[f]['res'], r[f].get('leig', 0)) for f in forms), '%.0f s' % r['sec'], flush=True)
