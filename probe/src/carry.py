"""March a named scene: python carryq.py SCENE h layers(0 none, 1 step's own, 2 and at least h/16, 3 and at least h/64) ntet n out.npz [fields] [steps] [reach] [offx,offy,offz]"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import resource
import sys
import time

import numpy as np

import scenes
import quick
from lean import Ball, Box, Room, RoundRoom, least, lengths

March = quick.use()


def build(s, t):
    c, R = scenes.pose(s, t)
    return Box(c, s["body"]["half"], R) if s["body"]["kind"] == "box" else Ball(c, s["body"]["rad"])


def loose(m, s, free, steps, out):
    """body free: starts at rest in still fluid, heavier than the fluid, load given; free = (density ratio, six loads)."""
    from lean import rot
    m.rho, m.extra = s["rho"], (free[0] - 1) * s["rho"]
    dt, b, v = s["dt"], m.body, np.zeros(6)
    K = dict(V=[], took=[], x=[], sec=[], E=[], loss=[])
    for i in range(steps):
        w = v[3:] * dt
        a = np.linalg.norm(w)
        b = b.at(b.c + v[:3] * dt, (rot(w, a) if a > 1e-14 else np.eye(3)) @ b.R)
        if True:                                                    # keep the points in columns: turning about z only
            c, z = b.R[0, 0], b.R[1, 0]
            q = np.hypot(c, z)
            b = b.at(b.c, np.array([[c, -z, 0], [z, c, 0], [0, 0, q]]) / q)
        r = m.step(b, dt, F=np.array(free[1], float))
        v = np.array(r["V"])
        for k, q in dict(V=v, took=r.get("took", 0), x=b.c, sec=r["t_step"], E=r["kinetic"], loss=r["loss"]).items():
            K[k].append(q)
        print(i, np.round(v, 6), "steps", r.get("took"), "sec %.0f" % r["t_step"], flush=True)
        np.savez_compressed(out, **{k: np.array(q) for k, q in K.items()})


def main():
    name, h, lay, nt, n, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    fields = sys.argv[7] if len(sys.argv) > 7 else "awbp"
    s = scenes.scene(name)
    steps = int(sys.argv[8]) if len(sys.argv) > 8 and int(sys.argv[8]) else s["steps"]
    reach = float(sys.argv[9]) if len(sys.argv) > 9 else 2.0
    off = tuple(float(v) for v in sys.argv[10].split(",")) if len(sys.argv) > 10 else (0, 0, 0)
    more = eval(sys.argv[11], {}) if len(sys.argv) > 11 else {}
    sol = more.pop("sol", {})
    free = more.pop("free", None)
    r = s["room"]
    room = Room(r["lo"], r["hi"]) if r["kind"] == "box" else RoundRoom(r["cen"], r["rad"])
    rho, dt = s["rho"], s["dt"]
    m = March(room, build(s, 0.0), h, mu=1.0, rho=0.0, fields=fields, ntet=nt, n=n, reach=reach, off=off, **more,
              layers=lengths(1.0, rho / dt, h, least=least(build(s, 0.0), h)) if lay else ())
    for k, v in sol.items():
        assert hasattr(m, k), k
        setattr(m, k, v)
    if free is not None:
        return loose(m, s, free, steps, out)
    V0 = np.concatenate(scenes.rate(s, 0.0))
    if s["start"] == "slow":
        r0 = m.step(build(s, 0.0), None, V=V0)
        print("rest", np.round(r0["fluid"], 4), m.info, flush=True)
    m.rho = rho
    P = scenes.probes(s)
    keep = {k: [] for k in "t F T K Kold Kdiff D sec unk nnz fgb volerr resid u S took meas tset tmake tfast".split()}
    for i in range(1, steps + 1):
        t = i * dt
        V = np.concatenate(scenes.rate(s, t))
        for a in quick.CLK:
            quick.CLK[a] = 0.
        q = m.step(build(s, t), dt, V=V)
        f = np.array(q["fluid"])
        lhs, rhs = f @ V, (q["K"] - q["Kold"] + q["Kdiff"]) / dt + q["loss"]
        u = np.full((len(P), 3), np.nan)
        sp_ = m.space
        for j, x in enumerate(P):
            inside = sp_.body.inside(x[None])[0] or (room.round and not room.ball.inside(x[None])[0])
            if not inside:
                c = np.minimum(np.floor((x - sp_.o) / h).astype(int), sp_.nc - 1)
                u[j] = sp_.velocity(tuple(int(v) for v in c), x[None], m.x)[0]
        big = np.prod(room.hi - room.lo) if not room.round else 4 / 3 * np.pi * room.ball.a ** 3
        for k, v in dict(t=t, F=f[:3], T=f[3:], K=q["K"], Kold=q["Kold"], Kdiff=q["Kdiff"], D=q["loss"], sec=q["t_step"],
                         unk=q["unknowns"], nnz=q["nnz"], fgb=q.get("factor_GB", 0), volerr=q["volume"] + q["volume_body"] - big,
                         resid=(lhs - rhs) / max(abs(lhs), abs(q["loss"])), u=u, S=np.array(q["S"]), took=q.get("took", 0), meas=q.get("measure", 0.),
                         tset=q["t_setup"], tmake=q.get("t_make", 0.), tfast=q.get("t_fast", q["t_solve"])).items():
            keep[k].append(v)
        mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"{i:3d} t {t:.3f} F {np.round(f, 4)} K {q['K']:.6g} D {q['loss']:.6g} res {keep['resid'][-1]:.1e} pts {q['points']}"
              f" unk {q['unknowns']} setup {q['t_setup']:.1f} solve {q['t_solve']:.1f} s steps {q.get('took', 0)} mem {mem:.2f} GB", flush=True)
        a = {k: np.array(v) for k, v in keep.items()}
        np.savez_compressed(out, vol=np.zeros(i), warn=np.zeros(i), iters=np.zeros(i), mem_gb=mem, unknowns=q["unknowns"],
                            layers=m.arg["layers"], h=h, **a)


if __name__ == "__main__":
    main()
