"""python run1.py scene gap h k kind norm pose [n]  -> one line of json; several cases separated by '/' """
import sys, json, time, numpy as np
from scenes import make
from form import Form, resist, back
POSE = {'0': (0., (0., 0.)), '1': (.4, (.1, .2)), '2': (.9, (.37, .61)), '3': (0., (.6, 0.)), '4': (.2, (.3, .7)), '5': (1.2, (.5, .5)), '6': (.7, (.13, .9))}


def value(F, x, Q):
    """velocity of the solutions x at points Q: (columns, points, 2)."""
    out = np.zeros((x.shape[1], len(Q), 2))
    for m, p in enumerate(Q):
        i, j = np.floor(p / F.h).astype(int); C = F.columns(p[None], i, j); y = x[F.dofs(i, j)]
        if C.shape[0] == 6: out[:, m, 0] = C[2, :, 0] @ y; out[:, m, 1] = -C[1, :, 0] @ y
        else: out[:, m] = (C[:, 0, :, 0] @ y).T
    return out


def one(a):
    name, g, h, k, kind, norm, pose = a[:7]; n = int(a[7]) if len(a) > 7 else 8; be = float(a[8]) if len(a) > 8 else 1.; t = time.time(); ang, sh = POSE[pose]; g, h, k = float(g), float(h), int(k)
    nm, _, al = name.partition('@'); al = float(al) if al else 0.
    sc, Q = make(nm, g); s1 = sc.placed(ang, sh); r = dict(name=name, g=g, h=h, k=k, kind=kind, norm=int(norm), pose=pose, n=n, beta=be)
    if kind == 'P':
        from present import Present
        F = Present(s1, h).build(n, mass=al > 0); F.K = F.K + al * F.M if al else F.K; R, x = F.resist(True); r.update(N=F.N, rows=F.nr, res=float(F.res))
    else:
        F = Form(s1, h, k, kind=kind[0], norm=bool(int(norm)), unit='u' in kind, plain='p' in kind, power=3 if '3' in kind else 2, wallrigid='w' in kind).build(n, beta=be, mass=al > 0); F.K = F.K + al * F.M if al else F.K; i = {}; R, x = resist(F, i, True)
        if 'w' in kind:                       # everything moved together by one length in x, y: energy, and force on each body, against R itself
            m = len(R) // 3; e = [np.tile(np.eye(3)[a], m) for a in (0, 1)]; dg = np.sqrt(np.diag(R)[:-3]); r['all'] = [[float(q @ R @ q), float(np.abs((R @ q)[:-3] / dg ** 2).max())] for q in e]; R = R[:-3, :-3]; x = x[:, :-3]
        r.update(N=i['n'], ridge=i['ridge'], res=i['res'], np=F.np)
    r['R'] = back(R, ang).tolist()
    if len(Q):
        from geom import turn
        v = value(F, x, turn(Q, ang) + np.array(sh)); c, s = np.cos(ang), np.sin(ang); v = v @ np.array([[c, -s], [s, c]])       # back to body axes
        m = v.shape[0] // 3; T = np.kron(np.eye(m), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])); r['v'] = np.einsum('ab,bpc->apc', T.T, v).tolist()
    r['t'] = round(time.time() - t, 1); return r


if __name__ == '__main__':
    f = open(sys.argv[1], 'a')
    for c in ' '.join(sys.argv[2:]).split('/'):
        try: r = one(c.split())
        except Exception as e: r = dict(case=c, error=repr(e)[:300])
        f.write(json.dumps(r, default=float) + '\n'); f.flush(); print({k: v for k, v in r.items() if k not in ('R', 'v')}, np.round(np.diag(r['R']), 5).tolist() if 'R' in r else '', flush=True)
