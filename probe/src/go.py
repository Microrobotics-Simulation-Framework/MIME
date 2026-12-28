"""python go.py SCENE OUT.npz [steps] ['dict(..)']: march a scene of scenes2.py (also drop-..); steps 0: only the flow at rest at the
start, all unit motions; steps < 0: whole path. dict: h, nang, n, nk, reach, end (True: rest at the END of the path)."""
import multiprocessing
import resource
import sys
import time

import numpy as np

import lean
import many
import scenes2
from lean import Ball, Box, lengths
from scenes import rot


def build(s, P):
    return [Ball(c, b["rad"]).at(c, R) if b["kind"] == "ball" else Box(c, b["half"], R) for b, (c, R) in zip(s["bodies"], P)]


def gap(s, P):
    """smallest way between bodies and walls."""
    B = [(np.array(c), np.array(b.get("half", [0, 0, 0])), b.get("rad", 0.0)) for b, (c, _) in zip(s["bodies"], P)]
    hi = np.array(s["room"]["hi"])
    g = [min((c - h - r).min(), (hi - c - h - r).min()) for c, h, r in B]
    if len(B) == 2:
        g.append(np.linalg.norm(np.maximum(np.abs(B[0][0] - B[1][0]) - B[0][1] - B[1][1], 0)) - B[0][2] - B[1][2])
    return min(g)


def main(pool):
    name, out = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else -1
    k = eval(sys.argv[4], {}) if len(sys.argv) > 4 else {}
    h, nang, n = k.pop("h", 1.0), k.pop("nang", 72), k.pop("n", 4)
    end = k.pop("end", False)
    k.pop("helpers", 0)
    free = name.startswith("drop")
    s = (scenes2.drop if free else scenes2.scene2)(name)
    N, dt, rho = s["steps"], s["dt"], s["rho"]
    if end:
        s["paths"] = [dict(p, c0=tuple(np.array(p["c0"]) + np.array(p["d"]) * N * dt)) for p in s["paths"]]
    steps = N if steps < 0 else steps
    room = lean.Room(s["room"]["lo"], s["room"]["hi"])
    L = lengths(1.0, rho / dt if steps else 0.0, h, least=1 / 16)
    g = k.pop("gap", None) or (.0224 if free else min(gap(s, scenes2.poses(s, i * dt)) for i in ([0] if not steps else [0, N])))
    fine, q = [], 1.0
    while 2 * L[0] * q > g / 2 * (1 + 1e-9):
        q /= 4
        fine.append(q)
    P = scenes2.poses(s, 0.0)
    nb = len(P)
    pts = many.Rays(nang, n) if s["bodies"][0]["kind"] == "ball" else many.Bricks(n)
    m = many.March(room, build(s, P), h, pts, layers=L, fine=fine, pool=pool, **k)
    say = lambda i, q: print(i, "F", np.round(q["fluid"].reshape(nb, 6), 3).tolist(), "K %.6g D %.6g pts %.2fM unk %d big %d nnz %.1fM vol %.1e set %.0f solve %.0f s mem %.1f with helpers %.1f" % (
        q["K"], q["loss"], q["points"] / 1e6, q["unknowns"], q["biggest"], q["nnz"] / 1e6, q["volume"] - np.prod(room.hi), q["t_setup"], q["t_solve"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, many.memory(m.pool)), flush=True)
    print(name, "gap", g, "layers", L, "shells", m.shells, flush=True)
    keep, first = {a: [] for a in "t F T K Kold Kdiff D sec unk nnz vol u U c mem pts".split()}, {}
    V = np.concatenate([np.concatenate(v) for v in scenes2.rates(s, 0.0)])
    if s["start"] == "slow":
        m.rho = rho
        r = m.step(build(s, P), None, V=V)
        say("rest", r)
        f = r["fluid"].reshape(nb, 6)
        first = dict(F0=f[:, :3], T0=f[:, 3:], K0=r["K"], S0=r["S"])
        np.savez_compressed(out, layers=L, h=h, **first)
    m.rho = rho
    c, R = [np.array(p[0], float) for p in P], [p[1] for p in P]
    U = np.zeros(6 * nb)
    probes = scenes2.probes2(s)
    for i in range(1, steps + 1):
        if free:
            c = [c[0] + dt * U[:3]]
            w = U[3:]
            R = [rot(w, np.sqrt(w @ w) * dt) @ R[0]]
            b = [Ball(c[0], 1.0).at(c[0], R[0])]
            q = m.step(b, dt, load=np.r_[s["W"], 0, 0, 0], mass=s["mass"])
        else:
            Q = scenes2.poses(s, i * dt)
            c, b = [p[0] for p in Q], build(s, Q)
            q = m.step(b, dt, V=V)
        U = q["V"]
        f = q["fluid"].reshape(nb, 6)
        u = np.full((len(probes), 3), np.nan)
        for j, x in enumerate(probes):
            if m.space.inside(x[None])[0] < 0:
                k_ = np.minimum(np.floor((x - m.space.o) / h).astype(int), m.space.nc - 1)
                u[j] = m.space.velocity(tuple(int(v) for v in k_), x[None], m.x)[0]
        mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        for a, v in dict(t=i * dt, F=f[:, :3], T=f[:, 3:], K=q["K"], Kold=q["Kold"], Kdiff=q["Kdiff"], D=q["loss"], sec=q["t_step"], unk=q["unknowns"], nnz=q["nnz"],
                         vol=abs(q["volume"] / np.prod(room.hi) - 1), u=u, U=U.copy(), c=c[0], mem=mem, pts=q["points"]).items():
            keep[a].append(v)
        say(i, q)
        if free:
            print("   speeds", np.round(U, 5).tolist(), "gap %.5f" % (c[0][2] - 1), flush=True)
            if c[0][2] - 1 + dt * U[2] <= 0:
                print("STOP: the next place would cut the wall")
                steps = i
        np.savez_compressed(out, layers=L, h=h, warn=np.zeros(i), iters=np.zeros(i), **first, **{a: np.array(v) for a, v in keep.items()})
        if free and steps == i:
            break


if __name__ == "__main__":
    with multiprocessing.get_context("spawn").Pool(eval(sys.argv[4], {}).get("helpers", 4) if len(sys.argv) > 4 else 4, many.one) as p:
        main(p)
