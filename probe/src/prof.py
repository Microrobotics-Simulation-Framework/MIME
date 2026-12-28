"""Where the building time goes: python prof.py OUT.json SCENE
SCENE: a pose of poses.py (rest), 'near' uses one more shell, or 'dense' (one step of straight-dense-b after its slow start)."""
import json
import sys
import time

import numpy as np

import dist
import fast
import lean
import quad
import scenes
from carry import build
from lean import Box, March, Room, lengths
from poses import POSES

T = {}


def clock(mod, name, key):
    f = getattr(mod, name)

    def g(*a, **k):
        t = time.perf_counter()
        r = f(*a, **k)
        T[key] = T.get(key, 0) + time.perf_counter() - t
        return r
    setattr(mod, name, g)


def main():
    out, pose = sys.argv[1:3]
    more = dict(tensor=0 if pose == "tilted" else 2, gs=2, inward=True, reach=3.)
    if pose == "dense":
        s = scenes.scene("straight-dense-b")
        rho, dt = s["rho"], s["dt"]
        b, b1 = build(s, 0.0), build(s, dt)
        m = March(Room((0, 0, 0), (8, 6, 6)), b, 1.0, n=4, layers=lengths(1.0, rho / dt, 1.0, least=1 / 16), **more)
        m.step(b, None, V=np.eye(6)[0])
        m.rho, al = rho, rho / dt
    else:
        if pose == "near":
            more["fine"] = (.25,)
        b1 = Box(*POSES[pose])
        m = March(Room((0, 0, 0), (8, 6, 6)), b1, 1.0, n=4, layers=lengths(1.0, 0.0, 1.0, least=1 / 16), **more)
        dt, al = None, 0.0
        fast.rows(np.zeros((1, 3)), 1.0, np.zeros((1, 1)), np.zeros((1, 1, 3)), np.zeros((1, 1, 3, 3)), True, np.zeros((1, 3)), np.zeros((1, 3, 3)), np.ones(1), 0)
        b1.smooth(b1.c + 2.0 * np.eye(3))
    clock(dist, "surface", "distance")
    clock(lean.Space, "factors", "factors (with distance)")
    clock(lean.Space, "rigid", "rigid")
    clock(fast, "rows", "rows")
    clock(lean, "local", "local (all of factors, rows, products)")
    clock(lean.Space, "velocity", "old flow (with its factors)")
    clock(lean.sp, "csr_matrix", "sparse sums")
    cells = []
    gen = March.points

    def points(self, new, old):
        it = gen(self, new, old)
        while True:
            t = time.perf_counter()
            try:
                q = next(it)
            except StopIteration:
                return
            T["points"] = T.get("points", 0) + time.perf_counter() - t
            t = time.perf_counter()
            yield q
            if q[1] is not None:
                cells.append([q[0], len(q[1]), time.perf_counter() - t])
    March.points = points
    asm = March.assemble

    def assemble(self, *a):
        t = time.perf_counter()
        r = asm(self, *a)
        T["assemble"] = time.perf_counter() - t
        return r
    March.assemble = assemble
    r = m.step(b1, dt, V=np.eye(6)[0])
    tim = dict(T)
    # what each point carries: friction of the push (and the flow's square, dense)
    sp_, x = m.space, m.x
    E, D, tag, G = [], [], [], []
    m.cache = {}
    done = []
    for c, X, w, inn, far in gen(m, sp_, None):
        f = ~inn
        if not f.any():
            continue
        X, w = X[f], w[f]
        e = np.empty(len(X))
        for g in sp_.groups(X):
            for a in range(0, len(g), 1500):
                o = g[a:a + 1500]
                y = X[o]
                (S, Z), film, H, ids = sp_.fieldlists(c, y)
                q = np.sqrt(w[o])
                B = fast.rows((y - sp_.o) / sp_.h - np.array(c), 1.0, *S, film, H[1], H[2], q, 0)[0] @ x[np.concatenate(ids[0])]
                if len(Z[0]):
                    B = B + fast.rows(sp_.own(y)[1], 1.0, *Z, False, H[1], H[2], q, 0)[0] @ x[np.concatenate(ids[1])] @ lean.turn(sp_.body.R).T
                if np.any(H[0]):
                    G6 = sp_.rigid(y, H)[1] @ x[-6:]
                    B = B + np.stack([np.sqrt(2) * G6[i, i] * q for i in range(3)] + [(G6[(i + 1) % 3, (i + 2) % 3] + G6[(i + 2) % 3, (i + 1) % 3]) * q for i in range(3)], 1)
                e[o] = (B ** 2).sum(1)
        E.append(e)
        dd = b1.dist(X)[0]
        wall = np.minimum(X, np.array([8., 6, 6]) - X).min(1)
        D.append(np.stack([dd, wall], 1))
        done.append([c, float(e.sum())])
    E, D = np.concatenate(E), np.concatenate(D)
    s = np.sort(E)
    low = {str(p): float(np.searchsorted(np.cumsum(s), p * s.sum()) / len(s)) for p in (1e-4, 1e-3, 1e-2)}
    zone = {}
    for nm, k in dict(layer=D[:, 0] < .125, mid=(D[:, 0] >= .125) & (D[:, 0] < .5), outer=(D[:, 0] >= .5) & (D[:, 0] < 1.5), away=D[:, 0] >= 1.5, wall=D[:, 1] < .125).items():
        zone[nm] = [float(k.mean()), float(E[k].sum() / E.sum())]
    json.dump(dict(scene=pose, times=tim, cells=cells, energy=done, low=low, zone=zone, S=np.diag(np.array(r["S"])).tolist(), points=r["points"], unknowns=r["unknowns"], nnz=r["nnz"],
                   setup=r["t_setup"], solve=r["t_solve"], check=float(E.sum() - r["loss"]) / r["loss"], cpu=time.process_time()), open(out, "w"), default=lambda v: v.item())
    print(json.dumps(tim, indent=1), low, zone, r["t_setup"], r["t_solve"], E.sum(), r["loss"])


if __name__ == "__main__":
    main()
