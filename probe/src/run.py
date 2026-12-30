"""March a scene with carrying: python run.py SCENE-DENSITY-STEP OUT.json key=value ...
SCENE as in scenes.py; DENSITY thin, mid, dense or a number; STEP a (.1), b (.05), c (.025), d (.0125) or a number.
keys: rule=way (rule.py, with e, sub, order (looks a piece); e=0: the two-step backward rule) | look (one straight look back, as r4tron) | stand (round 6: the old flow stands still)
 n (points a way through each piece of a cell; round rooms: along each ray)  ntet (points a side of a tetrahedron, bodies tilted any way; 0: n - 2, at least 2)  steps or T (end)  h  load=fx,fy,fz,tx,ty,tz (then the solid is free)  ratio (solid's density over the fluid's)  V (start speeds)  again (second reading with one more point: 0 never, 1 at the start and after the last step, 2 every step)
 ladder (factor between lengths)  reach  off (shift of the room lattice, cells)  save=1 (the flow on two planes after each step)
 ends=0 (control: no cut where the walls' functions end)  still=1 (start in fluid at rest)  start=soft or sudden (fluid at rest; soft: speed sin^2(pi t/.8) up to t = .4, then 1)  stop=TIME (speed nought after it)  push=1 (free scene: loads of free_load)  workers  follow=numbers or lift (controls)
Nothing is chosen by scene: lengths, reach, points and cuts follow the same rule for every body."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import resource
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Ro

import lean
import mine
import quick
import rule
import scenes
from lean import Ball, Box, SkewBox, Room, RoundRoom, least, lengths


def scene(name):
    b, r, d = name.split("-")
    s = scenes.scene(b + "-mid-b")
    s.update(name=name, rho=scenes.RHO[r] if r in scenes.RHO else float(r), dt=dict(scenes.DT, d=.0125)[d] if d in "abcd" else float(d))
    return s


def way(s, t):
    """way and speed of the scene's clock: told motion starts softly (sin^2 over T0 = .4) or at once"""
    T0 = .4
    if s.get("stop") and t > s["stop"] + 1e-12:         # stopped at once: up to and at `stop` it moves
        return way(s, s["stop"])[0], 0.
    if s.get("soft") and t < T0:
        return t / 2 - T0 / (2 * np.pi) * np.sin(np.pi * t / T0), np.sin(np.pi * t / T0 / 2) ** 2
    return (t - T0 / 2, 1.) if s.get("soft") else (t, 1.)


def rate(s, t):
    u, v = way(s, t)
    V = np.concatenate(scenes.rate(s, u))
    if np.any(s.get("shift", 0)):                       # the speed where the carried lattice has its knot
        V[:3] += np.cross(V[3:], scenes.pose(s, u)[1] @ s["shift"])
    return v * V


def free_load(rho, vol, half):
    """push of the free scene of the reference seat: until t = .4, x sin^2(pi t / .4); solid twice as dense as the fluid"""
    m, h = 2 * rho * vol, np.array(half)
    I = m / 3 * np.array([h[1] ** 2 + h[2] ** 2, h[0] ** 2 + h[2] ** 2, h[0] ** 2 + h[1] ** 2])
    P = np.concatenate([(m + rho * vol) * np.array([.9, .3, .1]), (I + .3 * rho * vol) * np.array([1.2, .9, 1.5])]) / .2
    return lambda t: P * (np.sin(np.pi * t / .4) ** 2 if t < .4 else 0.)


def apart(half):
    """own axes least along the faces: smallest sum over faces of area x (cosines of its normal to the axes)^4. No number to choose; nothing to decide for a ball"""
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    h = np.array(half); A = np.array([h[1] * h[2], h[2] * h[0], h[0] * h[1]]) / (h[0] * h[1] + h[1] * h[2] + h[2] * h[0])
    f = lambda v: float((A[:, None] * Rotation.from_rotvec(v).as_matrix() ** 4).sum())
    b = min((minimize(f, v, method="BFGS", options=dict(gtol=1e-10)) for v in ([.6, .6, .6], [.7, .1, .3], [.1, .7, .2], [.3, .2, .8])), key=lambda r: round(r.fun, 9))
    return Rotation.from_rotvec(b.x).as_matrix()


def solid(s, t):
    c, R = scenes.pose(s, way(s, t)[0])
    if s.get("shape"):
        Q = s.get("skew")
        import shapes3
        return shapes3.Prism(c + R @ s["shift"], s["body"]["half"], R if Q is None else R @ Q, Q, s["shape"], s["shift"])
    if s.get("skew") is not None:                                   # own axes turned by `skew` rad about the third axis against the sides
        Q = s["skew"]
        return SkewBox(c, s["body"]["half"], R @ Q, Q)
    if s["body"]["kind"] == "box":
        return Box(c, s["body"]["half"], R)
    b = Ball(c, s["body"]["rad"])
    return b if s.get("own") is None else b.at(c, R @ s["own"])


def body_energy(m, rho):
    b, V = m.body, m.x[-6:]
    return .5 * rho * float(b.vol * V[:3] @ V[:3] + (np.trace(b.inertia()) * V[3:] @ V[3:] - V[3:] @ b.inertia() @ V[3:]))


def main():
    a = dict(rule="way", e=".25", sub="1", order="4", n="3", steps="0", h="1", load="", ratio="1", workers="4", T="0", nang="60", V="", still="0", follow="pull", start="", push="0", ntet="0", rise="4", ends="1", again="1", stop="0", ladder="4", shape="", shift="0,0", begin="", was="same", dt="0", lm="0", reach="1.5", off="0,0,0", save="0", skew="0")
    name, out = sys.argv[1:3]
    for z in sys.argv[3:]:
        k, v = z.split("=")
        assert k in a, k
        a[k] = v
    s = scene(name)
    s["soft"], s["stop"] = a["start"] == "soft", float(a["stop"])
    a["still"] = "1" if a["start"] else a["still"]
    h, rho, dt, n = float(a["h"]), s["rho"], float(a["dt"]) or s["dt"], int(a["n"])
    steps = int(a["steps"]) or (int(round(float(a["T"]) / dt)) if float(a["T"]) else s["steps"])
    r = s["room"]
    room = Room(r["lo"], r["hi"]) if r["kind"] == "box" else RoundRoom(r["cen"], r["rad"])
    look = lambda k: None if k == "0" else mine.HALFTURN if k == "half" else apart(s["body"]["half"]) if k == "least" else Ro.random(random_state=int(k[4:])).as_matrix() if k.startswith("seed") else scenes.rot((0, 1, 0), float(k[1:])) if k[0] == "y" else scenes.rot((1, 0, 0), float(k[1:])) if k[0] == "x" else scenes.rot((0, 0, 1), float(k))
    s["skew"] = look(a["skew"])
    if s["body"]["kind"] == "ball":
        s["own"], s["skew"] = s["skew"], None
    print("own axes against the sides", s["skew"], flush=True)
    s["shape"], s["shift"] = a["shape"], np.array([*map(float, a["shift"].split(",")), 0.])
    b0 = solid(s, 0.)
    two, e = a["rule"] == "way", float(a["e"])
    g = dt if not two or e == 1 else (1 - e) * dt / 2 if e else dt / 1.5      # the first solve's share of the step sets the thinnest layer
    g *= (float(a["lm"]) or dt) / dt                      # lm: the layer lengths of another step (a march may then change its step)
    kw = dict(mu=1., rho=rho, extra=(float(a["ratio"]) - 1) * rho, fields="ap", ntet=int(a["ntet"]) or (n if r["kind"] != "box" else max(2, n - 2)), n=n, reach=float(a["reach"]), off=tuple(float(v) for v in a["off"].split(",")), gs=2, tensor=2, inward=True, rise=int(a["rise"]), ends=a["ends"] == "1", nang=int(a["nang"]),
              layers=lengths(1., rho / g, h, float(a["ladder"]), least(b0, h)), sub=int(a["sub"]), workers=int(a["workers"]))
    m = rule.March(room, b0, h, e=float(a["e"]), follow=a["follow"], order=int(a["order"]), **kw) if two else rule.Base(room, b0, h, carry=a["rule"], **kw)
    V0 = np.array([float(v) for v in a["V"].split(",")]) if a["V"] else rate(s, 0.)
    first = 1
    if a["begin"]:                                      # go on from the state another run left (its lattice, layers and rule must be the same)
        z = np.load(a["begin"])
        first = int(round(float(z["t"]) / dt)) + 1
        m.body, new = solid(s, float(z["t"])), s["skew"]
        if a["was"] != "same":                          # the lattice of the march that left the state
            s["skew"] = look(a["was"])
            m.body = solid(s, float(z["t"]))
            s["skew"] = new
        m.space = lean.Space(room, m.body, **m.arg)
        m.x, m.y, m.last, m.lost, m.al = z["x"], z["y"], float(z["last"]), float(z["lost"]), float(z["al"])
        assert np.allclose(m.body.R, z["R"]) and len(m.x) == m.space.nf + 6, "not the same run"
        V0, q = m.x[-6:].copy(), dict(fluid=[0.] * 6, S=None, loss=m.lost)
        print("goes on from", a["begin"], "step", first, flush=True)
    else:
        q = rule.March.rest(m, b0, V0)
    print("rest", np.round(q["fluid"], 5), {k: v for k, v in m.info.items()}, flush=True)
    def second():
        """R7PTS's witness: the solved flow read again with one more point a way."""
        z = m.witness()
        print("    read again with one more point: loss %+.2e, motion energy %+.2e, energy of the solve %+.2e%s" % (*z, "   TOO FEW POINTS" if abs(z[2]) > .01 else ""), flush=True)
        return z
    seen = second() if a["again"] != "0" and m.lost and not a["begin"] else None
    if a["still"] == "1" and not a["begin"]:
        m.x[:-6] = 0.
        m.x[-6:] = 0.
        m.last, q["fluid"] = 0., [0.] * 6
        V0 = np.zeros(6)
    F = np.array([float(v) for v in a["load"].split(",")]) if a["load"] else None
    if a["push"] == "1":
        F = free_load(rho, b0.vol, b0.half)
    rows = [dict(t=0., F=q["fluid"], V=V0.tolist(), c=b0.c.tolist(), R=b0.R.tolist(), S=q["S"], D=q["loss"], K=.5 * rho * m.last, again=seen)]
    keep = []
    e = (m.e or 1 / 16) if two else 1.
    big = np.prod(room.hi - room.lo) if not room.round else 4 / 3 * np.pi * room.ball.a ** 3
    P = scenes.probes(s)
    for i in range(first, steps + 1):
        for k in quick.CLK:
            quick.CLK[k] = 0.
        t = (i - 1) * dt
        go_ = dt * (np.linalg.norm(m.x[-6:-3]) if F is not None else np.linalg.norm(rate(s, t + dt / 2)[:3]))
        if go_ > .5 * m.narrow(m.body):                 # known limit of the flow that carries: a step under half the narrowest gap
            print("    STEP TOO LONG FOR THE GAP: way %.3f, gap %.3f%s" % (go_, m.info["gap"], ": stopped" if F is not None else ""), flush=True)
            if F is not None:
                break
        if two:
            q = m.go(dt, (lambda u: (solid(s, t + u), rate(s, t + u))) if F is None else None, (lambda u: F(t + u)) if callable(F) else F)
        else:
            q = m.step(solid(s, t + dt), dt, V=rate(s, t + dt))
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
        if a["again"] == "2" or a["again"] == "1" and i == steps:
            w["again"] = second()
            w["too few points"] = bool(w["too few points"] or abs(w["again"][2]) > .01)
        if len(q) == 2:                                 # the step's force: the two solves' forces by their shares, dated at the middle
            w["force"] = ((1 - e) * np.array(q["first"]["fluid"]) + e * np.array(q["last"]["fluid"])).tolist()
            w["when"] = t + dt / 2
            if np.any(s["shift"]):                      # torque about the solid's middle
                f = np.array(w["force"])
                w["force"] = np.r_[f[:3], f[3:] + np.cross(scenes.pose(s, way(s, w["when"])[0])[1] @ s["shift"], f[:3])].tolist()
            print("    step's force at %.4f" % w["when"], np.round(w["force"], 4), flush=True)
        rows.append(w)
        keep.append([w["t"], *(w["force"] if "force" in w else w["last"]["fluid"]), *w["last"]["V"], *w["c"], w["last"]["K"], body_energy(m, float(a["ratio"]) * rho), float(w["too few points"])])
        np.savez_compressed(out.replace(".json", "_state%d.npz" % i), i=i, t=w["t"], x=m.x, y=m.y, last=m.last, lost=m.lost, al=m.al, R=m.body.R)
        z = np.array(keep)
        np.savez(out.replace(".json", ".npz"), t=z[:, 0], F=z[:, 1:4], T=z[:, 4:7], V=z[:, 7:10], w=z[:, 10:13], c=z[:, 13:16], K=z[:, 16], Kb=z[:, 17], warn=z[:, 18])
        if a["save"] == "1":
            X = scenes.planes(m.body.c, s["body"]["half"], room.hi - room.lo)
            np.savez(out.replace(".json", "_flow%02d.npz" % i), X=X.astype("f4"), u=m.space.look(X, m.x).astype("f4"), t=w["t"])
        json.dump(dict(args=a, scene=name, layers=m.arg["layers"], rows=rows), open(out, "w"), default=float)


if __name__ == "__main__":
    main()
