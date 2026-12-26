"""steps.py OUT key=value: steps of the solver with glued and with wide coarse cells; what is left after a few steps. h, gap, org, reach, n, plan=glued,wide"""
import sys, json, time, numpy as np
import geo, mix
from mix import Cols
a = dict(gap='0.1', h='1', org='31', reach='1.25', rich='2', n='5', beta='3', plan='glued,wide', keep='10,20', most='90'); a.update(q.split('=', 1) for q in sys.argv[2:]); h = float(a['h']); sc = geo.plate(float(a['gap'])); org = np.random.default_rng(int(a['org'])).random(3) - 1; org *= h; keep = tuple(map(int, a['keep'].split(','))); out = dict(args=a)
mk = lambda h, c=None: mix.Room(sc, h, org, 0, float(a['reach']), int(a['rich']) if c is None else c, int(a['n']), float(a['beta'])); R = mk(h); A = R.lv0; A.scale(); X = None


def kinds():
    z = np.zeros(A.N, int)                                       # 0 plain, 1 vector functions of the body, 2 scalar
    for i, k in enumerate(A.keys): c = Cols(k); z[A.off[i]:A.off[i + 1]] = [2 if n[0] == 3 else 1 if n[1] else 0 for n in c.name]
    return z


def look(e):
    """share of the error's energy: each kind alone (they overlap), sum over cells taken alone / whole (large = the cells cancel: a low mode), near and far"""
    q = lambda v: np.einsum('ak,ak->k', v, A.apply(v)); t = q(e); z = kinds(); near = np.concatenate([np.full(A.m[i], any(k)) for i, k in enumerate(A.keys)]); al = np.zeros(e.shape[1]); o = dict(size=np.sqrt(t / q(X)).tolist())
    for i in range(len(A.cells)): v = e[A.off[i]:A.off[i + 1]]; al += np.einsum('ak,ab,bk->k', v, A.B(i, 0), v)
    o['cells_alone'] = (al / t).tolist()
    for n, m in (('plain', z == 0), ('vector', z == 1), ('scalar', z == 2), ('near', near), ('far', ~near)): o[n] = (q(e * m[:, None]) / t).tolist()
    return o


def share(e):
    """largest share of the error's energy one exact coarse correction can take: r_c' K_c^-1 r_c, in the Galerkin sense, by steps on the coarse unknowns"""
    r = A.apply(e); t = np.einsum('ak,ak->k', e, r); C = R.lv[1]; down = lambda y: sum_(C, y); K = lambda v: down(A.apply(up(C, v))); f = down(r); x = np.zeros_like(f); res = f.copy(); p = res.copy(); d = np.ones(C.N); rz = np.einsum('ak,ak->k', res, res); g = 0
    for _ in range(150): q = K(p); al = rz / np.maximum(np.einsum('ak,ak->k', p, q), 1e-300); g = g + al * rz; x += al * p; res -= al * q; rn = np.einsum('ak,ak->k', res, res); p = res + rn / rz * p; rz = rn
    return (g / t).tolist()


def sum_(C, r):
    o = np.zeros((C.N, r.shape[1])); y = r * A.ti[:, None]
    for p, i, j in A.tr: np.add.at(o, j, np.einsum('ab,iak->ibk', p, y[i], optimize=True))
    return o * C.t[:, None]


def up(C, z):
    z = z * C.t[:, None]; e = np.zeros((A.N, z.shape[1]))
    for p, i, j in A.tr: e[i] += np.einsum('ab,ibk->iak', p, z[j], optimize=True)
    return e * A.ti[:, None]


for pl in a['plan'].split(','):
    if pl[:5] == 'glued': b, z = (pl.split(':') + ['32', '2'])[1:3] if ':' in pl else ('32', '2'); R.lv0.__dict__.pop('pt', None); R.setup(int(b), size=int(z))
    else:
        co = []; H = 2 * h
        _, code, rho = pl.split(':')                          # wide:LIST CODE:RIDGE
        while H <= 4: co.append(mk(H, int(code))); H *= 2
        R.setup_wide(co, ridge=float(rho))
    F = R.solve(int(a['most']), keep=keep); o = out[pl] = dict(R=F.tolist(), steps=R.steps, tail=R.tail.tolist(), last=R.last, store=R.store(), levels=[(len(l.cells), l.N) for l in R.lv])
    if X is None: X = R.x.copy()
    for k, x in R.kept.items(): e = x - X; o['look%d' % k] = look(e); print(pl, k, {q: np.round(v, 5).tolist() for q, v in o['look%d' % k].items()}, flush=True)
    if R.kept and h * 2 <= 4: k = max(R.kept); o['share%d' % k] = share(R.kept[k] - X); print(pl, 'share a coarse correction can take', np.round(o['share%d' % k], 3), flush=True)
    json.dump(out, open(sys.argv[1], 'w'))
