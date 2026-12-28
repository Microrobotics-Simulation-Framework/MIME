"""Points at rest: slow flow of one scene, layers of a given density and step, for several (points, rise). python ptest.py SCENE-DENSITY-STEP OUT.json "n:rise n:rise .." [where N2]
where N2: the loss and the motion energy of the first flow, read again with N2 points, by cell."""
import json, sys, time
import numpy as np
import lean, quad, rule, run
s = run.scene(sys.argv[1])
r, b = s["room"], None
b = run.solid(s, 0.)
room = lean.Room(r["lo"], r["hi"]) if r["kind"] == "box" else lean.RoundRoom(r["cen"], r["rad"])
g = .375 * s["dt"]
out = []
for q in sys.argv[3].split():
    n, rise, *ends = (int(v) for v in q.split(":"))
    m = rule.March(room, b, 1., e=.25, mu=1., rho=s["rho"], fields="ap", ntet=n, n=n, reach=1.5, gs=2, tensor=2, inward=True, nang=60, rise=rise, ends=bool(ends), layers=lean.lengths(1., s["rho"] / g, 1., least=lean.least(b, 1.)), workers=4)
    z = m.rest(b, np.concatenate(run.scenes.rate(s, 0.)))
    out.append(dict(n=n, rise=rise, ends=bool(ends), F=list(map(float, z["fluid"])), D=float(z["loss"]), K=.5 * m.last, points=m.info["points"], t=m.info["t_setup"]))
    print(out[-1], flush=True)
    if len(sys.argv) > 4 and len(out) == 1:
        E = {}
        for i, k in enumerate((n, int(sys.argv[5]))):
            m.n = m.ntet = k
            for c, X, w, inn, far in lean.March.points(m, m.space, None):
                if inn is None or far or inn.all():
                    continue
                for a in range(0, len(X), 6000):
                    Y, v = X[a:a + 6000][~inn[a:a + 6000]], w[a:a + 6000][~inn[a:a + 6000]]
                    if not len(Y):
                        continue
                    ids, K, M, _ = lean.local(m.space, c, Y, v)
                    y = m.x[ids]
                    E.setdefault(c, np.zeros((2, 2)))[i] += [y @ K @ y, .5 * y @ M @ y]
        T = sum(E.values())
        print("near cells: loss, motion energy with", n, T[0], "with", sys.argv[5], T[1], flush=True)
        for c, v in sorted(E.items(), key=lambda q: -abs(q[1][1, 0] - q[1][0, 0]))[:20]:
            print(c, np.round(v[1] - v[0], 4), np.round(v[1], 4), flush=True)
    json.dump(out, open(sys.argv[2], "w"))
