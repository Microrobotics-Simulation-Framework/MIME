"""One moving body with given velocity through a fixed lattice: implicit steps, optional transport along the old flow.
python motion.py out.json case kind h dt Re steps shift transport [norm] / ..."""
import sys, json, time, numpy as np
from geom import Scene, Solid, rect, turn, Quad
from form import Form, solve
from present import Present
D = rect(0, 0, 9, 6)


def scene(case, X):
    """body position X along its path; the crossing of a lattice line happens at X = 0."""
    W = Solid(outline=[D]); U = (1., 0.)
    if case == 'side': sc = Scene(D, [W, Solid([rect(3.4 + X, 2.3, 6 + X, 3.9)], body=0)], [(4.7 + X, 3.1)])          # right side comes to x = 6
    elif case == 'top': sc = Scene(D, [W, Solid([rect(3.4, 2.4 + X, 6.1, 4 + X)], body=0)], [(4.75, 3.2 + X)]); U = (0., 1.)
    elif case == 'slide': sc = Scene(D, [W, Solid([rect(3.4 + X, .1, 6 + X, 1.7)], body=0)], [(4.7 + X, .9)])           # along the floor, gap 0.1
    elif case == 'tilt':
        q = turn(rect(-1.3, -.8, 1.3, .8), .35); q = q - [q[:, 0].max(), 0] + [6 + X, 3.1]; sc = Scene(D, [W, Solid([q], body=0)], [q.mean(0)])
    elif case == 'tip': sc = Scene(D, [W, Solid([rect(4.37, 1 + X, 4.53, 3 + X)], body=0)], [(4.45, 2 + X)]); U = (0., 1.)     # thin plate, its end on y = 1
    elif case == 'close': sc = Scene(D, [W, Solid([rect(3.4, 2.4 + X, 6.1, 5 + X)], body=0)], [(4.75, 3.7 + X)]); U = (0., 1.)  # top side comes to y = 5, one unit under the roof
    elif case == 'post':                                                          # a side passes the end of a fixed thin wall
        o = [[0, 0], [6.4, 0], [6.4, 1.9], [6.56, 1.9], [6.56, 0], [9, 0], [9, 6], [0, 6]]
        sc = Scene(D, [Solid([rect(6.4, -1, 6.56, 1.9)], outline=[np.array(o)]), Solid([rect(3.4 + X, 2., 6 + X, 3.6)], body=0)], [(4.7 + X, 2.8)])
    elif case == 'disc': sc = Scene(D, [W, Solid([], circ=[(5 + X, 1.05, 1.)], body=0)], [(5 + X, 1.05)])
    return sc, np.array([U[0], U[1], 0.])


class Old:
    def __init__(s, F, x, U, dt): s.F, s.x, s.U, s.dt = F, x, U, dt

    def raw(s, P):
        F = s.F; out = np.zeros((2, len(P))); c = np.floor(P / F.h).astype(np.int64); inside = np.zeros(len(P), bool)
        for q in F.sc.solids:
            m = np.zeros(len(P), bool)
            for a in q.conv:
                e = np.roll(a, -1, 0) - a; m |= ((e[None, :, 0] * (P[:, 1:2] - a[:, 1]) - e[None, :, 1] * (P[:, 0:1] - a[:, 0])) >= 0).all(1)
            for a in q.circ: m |= np.hypot(P[:, 0] - a[0], P[:, 1] - a[1]) <= a[2]
            if q.body >= 0: o = F.sc.centres[q.body]; out[0, m] = s.U[0] - s.U[2] * (P[m, 1] - o[1]); out[1, m] = s.U[1] + s.U[2] * (P[m, 0] - o[0])
            inside |= m
        d = F.sc.dom; e = np.roll(d, -1, 0) - d; inside |= ~((e[None, :, 0] * (P[:, 1:2] - d[:, 1]) - e[None, :, 1] * (P[:, 0:1] - d[:, 0])) > 0).all(1)
        key = c[:, 0] * 100003 + c[:, 1]
        for k in np.unique(key[~inside]):
            m = np.flatnonzero((key == k) & ~inside); i, j = c[m[0]]; C = F.columns(P[m], i, j); y = s.x[F.dofs(i, j)]
            if C.shape[0] == 6: out[0, m] = y @ C[2]; out[1, m] = -(y @ C[1])
            else: out[:, m] = np.einsum('ckn,k->cn', C[:, 0], y)
        return out

    def __call__(s, P):
        u = s.raw(P)
        if s.dt: u = s.raw(P - s.dt * u.T)
        return u[:, None] if s.F.__class__ is Form else u


def run(case, kind, h, dt, Re, steps, shift, trans, norm=0, n=8):
    mk = lambda sc: Present(sc, h) if kind == 'P' else Form(sc, h, 2, norm=bool(norm))
    sh = np.array([shift, .61 * shift]); X0 = -(steps // 2 - .5) * dt; sc, U = scene(case, X0 - dt); F = mk(sc.placed(0., sh)).build(n); act = None; out = []
    L = 3
    if kind == 'P': x = F.resist(True)[1] @ U
    else:
        x = np.zeros(F.N); x[:3] = U; x = x + solve(F.K, np.arange(3, F.N), -(F.K @ x)[:, None])[:, 0]
    for m in range(steps):
        sc, U = scene(case, X0 + m * dt); G = mk(sc.placed(0., sh)); old = Old(F, x, U, dt if trans else 0.)
        G.build(n, mass=True, load=(lambda P: old(P)[:, 0]) if kind == 'P' and False else old); b = np.asarray(G.b).reshape(G.N, -1)[:, 0]
        A = Re / dt * G.M + G.K; b = Re / dt * b
        if kind == 'P': x = G.march(A, b, U); f = G.force; a = set(G.act[0]); rows = G.act[1]
        else:
            z = np.zeros(G.N); z[:3] = U; info = {}; x = z + solve(A, np.arange(3, G.N), (b - A @ z)[:, None], info=info)[:, 0]; f = (A @ x - b)[:3]; a = set(info['f']); rows = 0
        born = len(a - act) if act is not None else 0; died = len(act - a) if act is not None else 0; act = a; F = G
        e0 = float(np.ravel(G.e0)[0]); out.append([X0 + m * dt, *f.tolist(), born, died, rows, float(x @ (G.M @ x)), e0, float(x @ (G.K @ x)), info.get('ridge') if kind != 'P' else 0, info.get('res') if kind != 'P' else 0, len(a)])
    return out


if __name__ == '__main__':
    fo = open(sys.argv[1], 'a')
    for c in ' '.join(sys.argv[2:]).split('/'):
        c, _, opt = c.partition('@'); a = c.split(); t = time.time(); kw = {}
        if opt:
            import form; o = json.loads(opt.replace("'", '"')); kw = {k: o.pop(k) for k in ('n',) if k in o}; form.OPT.update(ridge=1e-14, it=6, dense=2500, drop=1e-30); form.OPT.update(o)
        try: r = dict(case=a[0], kind=a[1], h=float(a[2]), dt=float(a[3]), Re=float(a[4]), steps=int(a[5]), shift=float(a[6]), trans=int(a[7]), norm=int(a[8]) if len(a) > 8 else 0); r['out'] = run(*[r[k] for k in ('case', 'kind', 'h', 'dt', 'Re', 'steps', 'shift', 'trans', 'norm')], **kw); r['opt'] = opt
        except Exception as e: import traceback; r = dict(case=c, error=repr(e)[:300], tb=traceback.format_exc()[-600:])
        r['t'] = round(time.time() - t, 1); fo.write(json.dumps(r, default=float) + '\n'); fo.flush(); print({k: v for k, v in r.items() if k != 'out'}); [print(' '.join('%.6g' % v for v in l)) for l in r.get('out', [])]; sys.stdout.flush()
