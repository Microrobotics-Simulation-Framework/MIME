"""One body with given velocity, implicit steps with inertia, transport along the old flow; the same steps with the exact solve and with the cycle stopped early.
python move.py out.json "path set weight h dt Re steps shift" / ..."""
import sys, json, time, numpy as np
from fl import Space, Cycle
from kick import scene
STOP = [0, 1e-4, 1e-6, 1e-8, 1e-10]


class Old:
    """velocity of a computed flow anywhere: rigid in the body, zero in the wall; moved back along itself."""
    def __init__(s, sp, raw, c, U, dt): s.sp, s.x, s.c, s.U, s.dt = sp, raw, c, U, dt

    def raw(s, P):
        sp = s.sp; out = np.zeros((2, len(P))); ins = np.zeros(len(P), bool); H = sp.hq
        for q in sp.sc.solids:
            m = np.zeros(len(P), bool)
            for a in q.conv: e = np.roll(a, -1, 0) - a; m |= ((e[None, :, 0] * (P[:, 1:2] - a[:, 1]) - e[None, :, 1] * (P[:, 0:1] - a[:, 0])) >= 0).all(1)
            if q.body >= 0: o = sp.sc.centres[q.body]; out[0, m] = s.U[0] - s.U[2] * (P[m, 1] - o[1]); out[1, m] = s.U[1] + s.U[2] * (P[m, 0] - o[0])
            ins |= m
        d = sp.sc.dom; e = np.roll(d, -1, 0) - d; ins |= ~((e[None, :, 0] * (P[:, 1:2] - d[:, 1]) - e[None, :, 1] * (P[:, 0:1] - d[:, 0])) > 0).all(1)
        c = np.floor(P / H).astype(int); key = c[:, 0] * 100003 + c[:, 1]
        for k in np.unique(key[~ins]):
            m = np.flatnonzero((key == k) & ~ins); i, j = c[m[0]]; C = sp.cols(P[m], i, j); z = np.zeros(sp.nf); y = np.concatenate([s.x.get(n, z) for n in sp.nodes(i, j)] + [s.U, [0.], s.c]); out[0, m] = y @ C[2]; out[1, m] = -(y @ C[1])
        return out

    def __call__(s, P):
        u = s.raw(P); return s.raw(P - s.dt * u.T) if s.dt else u


def run(path, deg, wt, h, dt, Re, steps, shift):
    X0 = -(steps // 2 - .5) * dt; sh = np.array([9. + shift, 9. + .61 * shift]); U = np.array([1., 0, 0]) if path.split('_')[0] in ('side', 'slide', 'tilt') else np.array([0, 1., 0]); olds = None; out = []; nl = 1 + round(np.log2(2 / h)); ST = STOP if wt == 'F' else [0]
    for m in range(-1, steps):
        sp = Space(scene(path, X0 + m * dt).placed(0., sh), h, deg, wt); B = sp.rows(8, alpha=0 if m < 0 else Re / dt, old=olds); C = Cycle(sp, B, nl, 1e-10, 2 if wt == 'F' else 3); A = C.L[0]; new = []; f = []; its = []
        for k, tol in enumerate(ST):
            q = np.concatenate([U, np.eye(len(ST))[k]]) if m >= 0 else U
            if tol == 0 or m < 0: x, c = C.exact(q); its.append(0)
            else: H = C.pcg(q, 60, tol); x, c = H[-1]; its.append(len(H) - 1)
            ft = 0
            for kk, W, Rc, Rq in A.W: ft = ft + Rq[:, :3].T @ (W @ x[kk].ravel() + Rc @ c + Rq @ q)
            f.append(ft.tolist()); raw = np.einsum('kab,kb->ka', A.T, x); new.append(Old(sp, {n: raw[i] for n, i in A.id.items()}, c, U, dt))
        olds = new; out.append(dict(X=X0 + m * dt, f=f, it=its, n=A.n))
    return out


if __name__ == '__main__':
    fo = open(sys.argv[1], 'a')
    for c in ' '.join(sys.argv[2:]).split('/'):
        a = c.split(); t = time.time(); r = dict(case=c)
        try:
            r['out'] = run(a[0], a[1], a[2], float(a[3]), float(a[4]), float(a[5]), int(a[6]), float(a[7])); F = np.array([o['f'] for o in r['out'][1:]]); s = np.abs(F[:, 0]).max(); r['kick'] = [float(np.abs(np.diff(F[:, k], 2, 0))[1:].max() / s) for k in range(F.shape[1])]; r['off'] = [float(np.abs(F[:, k] - F[:, 0]).max() / s) for k in range(F.shape[1])]; r['F'] = float(s); r['it'] = np.array([o['it'] for o in r['out'][1:]]).max(0).tolist()
        except Exception as e: import traceback; r.update(error=repr(e)[:200], tb=traceback.format_exc()[-600:])
        r['t'] = round(time.time() - t, 1); fo.write(json.dumps(r) + '\n'); fo.flush(); print({k: v for k, v in r.items() if k != 'out'}, flush=True)
