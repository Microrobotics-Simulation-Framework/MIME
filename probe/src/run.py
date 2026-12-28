"""March a scene with carrying: python run.py SCENE-DENSITY-STEP OUT.json key=value ...
SCENE as in scenes.py; DENSITY thin, mid, dense or a number; STEP a (.1), b (.05), c (.025), d (.0125) or a number.
keys: rule=way (rule.py, with e, sub, order (looks a piece); e=0: the two-step backward rule) | look (one straight look back, as r4tron) | stand (round 6: the old flow stands still)
 n (points a cell)  steps or T (end)  h  load=fx,fy,fz,tx,ty,tz (then the solid is free)  ratio (solid's density over the fluid's)  V (start speeds)  still=1 (start in fluid at rest)  workers  follow=numbers or lift (controls)
Nothing is chosen by scene: lengths, reach, points and cuts follow the same rule for every body."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import resource
import sys

import numpy as np

import quick
import rule
import scenes
from lean import Ball, Box, Room, RoundRoom, least, lengths


def scene(name):
    b, r, d = name.split("-")
    s = scenes.scene(b + "-mid-b")
    s.update(name=name, rho=scenes.RHO[r] if r in scenes.RHO else float(r), dt=dict(scenes.DT, d=.0125)[d] if d in "abcd" else float(d))
    return s


def solid(s, t):
    c, R = scenes.pose(s, t)
    return Box(c, s["body"]["half"], R) if s["body"]["kind"] == "box" else Ball(c, s["body"]["rad"])


def main():
    a = dict(rule="way", e=".25", sub="1", order="4", n="4", steps="0", h="1", load="", ratio="1", workers="4", T="0", nang="60", V="", still="0", follow="pull")
    name, out = sys.argv[1:3]
    for z in sys.argv[3:]:
        k, v = z.split("=")
        assert k in a, k
        a[k] = v
    s = scene(name)
    h, rho, dt, n = float(a["h"]), s["rho"], s["dt"], int(a["n"])
    steps = int(a["steps"]) or (int(round(float(a["T"]) / dt)) if float(a["T"]) else s["steps"])
    r = s["room"]
    room = Room(r["lo"], r["hi"]) if r["kind"] == "box" else RoundRoom(r["cen"], r["rad"])
    b0 = solid(s, 0.)
    way, e = a["rule"] == "way", float(a["e"])
    g = dt if not way or e == 1 else (1 - e) * dt / 2 if e else dt / 1.5      # the first solve's share of the step sets the thinnest layer
    kw = dict(mu=1., rho=rho, extra=(float(a["ratio"]) - 1) * rho, fields="ap", ntet=n, n=n, reach=1.5, gs=2, tensor=2, inward=True, nang=int(a["nang"]),
              layers=lengths(1., rho / g, h, least=least(b0, h)), sub=int(a["sub"]), workers=int(a["workers"]))
    m = rule.March(room, b0, h, e=float(a["e"]), follow=a["follow"], order=int(a["order"]), **kw) if way else rule.Base(room, b0, h, carry=a["rule"], **kw)
    V0 = np.array([float(v) for v in a["V"].split(",")]) if a["V"] else np.concatenate(scenes.rate(s, 0.))
    q = rule.March.rest(m, b0, V0)
    print("rest", np.round(q["fluid"], 5), {k: v for k, v in m.info.items()}, flush=True)
    if a["still"] == "1":
        m.x[:-6] = 0.
        m.x[-6:] = 0.
        m.last = 0.
    F = np.array([float(v) for v in a["load"].split(",")]) if a["load"] else None
    rows = [dict(t=0., F=q["fluid"], V=V0.tolist(), c=b0.c.tolist(), R=b0.R.tolist(), S=q["S"], D=q["loss"], K=.5 * rho * m.last)]
    e = (m.e or 1 / 16) if way else 1.
    big = np.prod(room.hi - room.lo) if not room.round else 4 / 3 * np.pi * room.ball.a ** 3
    P = scenes.probes(s)
    for i in range(1, steps + 1):
        for k in quick.CLK:
            quick.CLK[k] = 0.
        t = (i - 1) * dt
        if way:
            q = m.go(dt, (lambda u: (solid(s, t + u), np.concatenate(scenes.rate(s, t + u)))) if F is None else None, F)
        else:
            q = m.step(solid(s, t + dt), dt, V=np.concatenate(scenes.rate(s, t + dt)))
            q = dict(last=dict(q, Kwas=q["Kold"], lost=q["Kdiff"], T=[q["T"]]))
        x = P[~m.body.inside(P) & (room.ball.inside(P) if room.round else True)]
        w = dict(t=t + dt, c=m.body.c.tolist(), R=m.body.R.tolist(), x=x.tolist(), u=m.space.look(x, m.x).tolist())
        w["too few points"] = max(abs(q_) for z in q.values() for q_ in z["T"]) > .01 * dt * q["last"]["loss"]      # carrying alone may not change the energy
        if w["too few points"]:
            print("    TOO FEW POINTS OR SUB-STEPS: carrying alone changed the energy by over 1 % of the rubbing", flush=True)
        for j, z in q.items():
            f, V, g = np.array(z["fluid"]), np.array(z["V"]), dt if len(q) == 1 else ((1 - e) * dt / 2 if j == "first" else e * dt)
            z["when"] = t + dt if j == "last" else t + g
            z["volume"] = float(z["volume"] + z["volume_body"] - big)
            z["stray"] = float(z["stray"] / big)
            z = w[j] = {k: v for k, v in z.items() if k not in ("volume_body", "t_step")}
            print("%3d %-5s t %.4f F %s V %s K %.5g D %.5g T/K %s lost/(D g) %.1e vol %.0e astray %.0e pts %d unk %d set %.0f solve %.0f mem %.1f" % (i, j, z["when"], np.round(f, 4), np.round(V, 4), z["K"], z["loss"],
                  " ".join("%+.0e" % (q_ / z["K"] if z["K"] else 0) for q_ in z["T"]), z["lost"] / z["loss"] / g, z["volume"], z["stray"], z["points"], z["unknowns"], z["t_setup"], z["t_solve"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6),
                  {k: round(v) for k, v in quick.CLK.items() if v > .5}, flush=True)
        if len(q) == 2:                                 # the step's force: the two solves' forces by their shares, dated at the middle
            w["force"] = ((1 - e) * np.array(q["first"]["fluid"]) + e * np.array(q["last"]["fluid"])).tolist()
            w["when"] = t + dt / 2
            print("    step's force at %.4f" % w["when"], np.round(w["force"], 4), flush=True)
        rows.append(w)
        json.dump(dict(args=a, scene=name, layers=m.arg["layers"], rows=rows), open(out, "w"), default=float)


if __name__ == "__main__":
    main()
