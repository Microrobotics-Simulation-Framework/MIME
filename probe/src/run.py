"""python run.py out.json "scene gap h set weight ridge patch pose nlevels steps [n]" separated by '/' """
import sys, json, time, numpy as np
from scenes import make
from form import back
from fl import Space, Cycle
POSE = {'0': (0., (0., 0.)), '1': (.4, (.1, .2)), '2': (.9, (.37, .61)), '3': (0., (.6, 0.)), '4': (.2, (.3, .7))}


def one(a):
    nm, g, h, deg, wt, ridge, patch, pose, nl, steps = a[:10]; g, h, ridge = float(g), float(h), float(ridge); n = int(a[10]) if len(a) > 10 else 8; tri = len(a) > 11 and a[11] == 't'; t = time.time()
    ang, sh = POSE[pose]; sc, _ = make(nm, g); s1 = sc.placed(ang, np.array(sh) + 9.); sp = Space(s1, h, deg, wt); C = Cycle(sp, sp.rows(n), int(nl), ridge, int(patch)); A = C.L[0]
    r = dict(tri=tri, name=nm, g=g, h=h, set=deg, wt=wt, ridge=ridge, patch=int(patch), pose=pose, nl=int(nl), N=A.n * A.f, np=sp.np, cells=[l.n for l in C.L]); X = []; F = []; r['it'] = []
    for m in range(sp.nq):
        q = np.eye(sp.nq)[m]; x, c = C.exact(q); X.append((x, c, q)); tot = np.sqrt(C.energy([(x, c, q)], 0)[0, 0]); nx = C.norm(x, c); ex = C.last[-1] / tot; e = []; f = []
        for y, d in C.pcg(q, int(steps), tri=tri):
            v = C.norm(y - x, d - c); e.append(v / tot)
            if len(e) > 2 and e[-1] < 1e-10: break
        k = lambda t, sc=1.: next((i for i, v in enumerate(e) if v * sc <= t), -1)
        r['it'].append(dict(tot=tot ** 2, own=nx, exact=ex, f4=k(1e-4), f8=k(1e-8), f8own=k(1e-8, tot / nx), F8=k(1e-4), least=min(e), rate=[float('%.2g' % v) for v in e[::4]]))
    r['R'] = back(C.energy(X, 0), ang).tolist(); r['rid'] = [float(ridge * (x * x).sum()) for x, _, _ in X]; r['t'] = round(time.time() - t, 1); r['f8'] = max((i['f8'] if i['f8'] >= 0 else 999) for i in r['it']); return r


if __name__ == '__main__':
    f = open(sys.argv[1], 'a')
    for c in ' '.join(sys.argv[2:]).split('/'):
        try: r = one(c.split())
        except Exception as e: import traceback; r = dict(case=c, error=repr(e)[:300], tb=traceback.format_exc()[-700:])
        f.write(json.dumps(r, default=float) + '\n'); f.flush(); print({k: v for k, v in r.items() if k not in ('R', 'it')}, [(i['f4'], i['f8'], i['f8own'], '%.1e' % i['least'], '%.1e' % i['exact']) for i in r.get('it', [])], np.round(np.diag(r['R']), 5).tolist() if 'R' in r else '', flush=True)
