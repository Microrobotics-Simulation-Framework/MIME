"""Where few points read low: solve with n, then the loss of that flow by cell with n and with more. python where.py n n2 'dict(..)' pose"""
import sys
import numpy as np
from lean import Box, March, Room, lengths, local
from poses import POSES
n, n2, more = int(sys.argv[1]), int(sys.argv[2]), eval(sys.argv[3], {})
al = more.pop("al", 0.0)
c, half, R = POSES[sys.argv[4]]
b = Box(c, half, R)
q = int(sys.argv[5]) if len(sys.argv) > 5 else 0
room = Room((0, 0, 0), (8, 6, 6))
m = March(room, b, 1.0, n=n, layers=lengths(1.0, al, 1.0, least=1 / 16), **more)
r = m.step(b, 1.0 if al else None, V=np.eye(6)[q])
E = {}
kinds = {}
for i, k in enumerate((n, n2)):
    M = March(room, b, 1.0, n=k, layers=lengths(1.0, al, 1.0, least=1 / 16), **more)
    for c, X, w, inn, far in M.points(m.space, None):
        f = ~inn
        if not f.any():
            continue
        ids, K, Ms, _ = local(m.space, c, X[f], w[f])
        K = K + al * Ms
        y = m.x[ids]
        E.setdefault(c, [0, 0])[i] += y @ K @ y
        if i and not far:
            for nm, s in m.space.start.items():
                z = np.where((ids >= s) & (ids < s + (m.space.m if nm == "p" else 3 * (np.prod(m.space.gb) if m.space.carried(nm) else m.space.m))), y, 0)
                kinds[nm] = kinds.get(nm, 0) + z @ K @ z
D = sorted(((v[1] - v[0], k, v) for k, v in E.items()), reverse=True)
print("push", np.array(r["S"])[q, q], "loss n", sum(v[0] for v in E.values()), "loss n2", sum(v[1] for v in E.values()))
for d, k, v in D[:14]:
    print(k, "%.4f  %.4f -> %.4f" % (d, *v))
print({k: round(float(v), 2) for k, v in kinds.items()})
