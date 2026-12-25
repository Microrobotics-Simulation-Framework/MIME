"""step of the force when a side along the lattice bares a whole row, against the lattice; and unknowns by kind of face.  args: seed out"""
import sys, json
from bf import *
seed = int(sys.argv[1]); rg = np.random.default_rng(seed); y0 = 6.2 + rg.random(); of = rg.uniform(0.9, 1.5, 4); Q = Quad(8); R = []; U = np.array([0.8, 0.6])
for H in (1.0, 0.5, 0.25, 0.125)[:int(sys.argv[3]) if len(sys.argv) > 3 else 4]:
    s = int(round(1 / H)); me = Mesh(14 * s, 14 * s, ((4 * s, 4 * s, 8 * s, 9 * s),) if seed % 2 else (), H); X, Y = me.xy[:, 0] * me.q, me.xy[:, 1] * me.q; g = lambda v: np.minimum(np.minimum(v, 14 - v), 1.0)
    me.psi = g(X) * (2 - g(X)) * g(Y) * (2 - g(Y)); me.psil = np.stack([me.T[n] @ me.psi[me.Tid[n]] for n in range(me.nl)]); me.psi1 = (np.abs(me.psil - 1) < 1e-14).all(1)
    for fm in ('none', 'BW', 'bnp', 'bnw', 'bnw2', 'bnw2v'):
        cache = {}; F = lambda x: Sys(Pose(me, [polybody((6 + of[2] + x, y0), np.pi / 2 * np.arange(4), of)], 1.0, fm), Q, cache); x = 1e-9
        S = F(x); a = S.drag(U)[0]; b = F(-x).drag(U)[0]; J = 2 * (a - b) - F(2 * x).drag(U)[0] + F(-2 * x).drag(U)[0]; p = S.p; d = [p.dryarea(n) if p.wet[n] else 0 for n in range(me.nl)] if fm != 'none' else []
        cut = [any(d[n] > 0 for n in me.faces[f][4:6]) for f in p.bubface]; zone = [any(not p.far[n] for n in me.faces[f][4:6]) for f in p.bubface]
        r = dict(seed=seed, H=H, form=fm, step=float(np.linalg.norm(J) / np.linalg.norm(a)), drag=float(-a @ U), nk=S.nk, nb=p.nb, cut=int(sum(cut)), zone=int(sum(zone)), res=S.res); R.append(r); print(r, flush=True); json.dump(R, open(sys.argv[2], 'w'))
