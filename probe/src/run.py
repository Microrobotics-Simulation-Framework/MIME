"""March a scene with carrying: python run.py SCENE-DENSITY-STEP OUT.json key=value ...
SCENE as in scenes.py; DENSITY thin, mid, dense or a number; STEP a (.1), b (.05), c (.025), d (.0125) or a number.
keys: rule=way (rule.py, with e, sub, order (looks a piece); e=0: the two-step backward rule) | look (one straight look back, as r4tron) | stand (round 6: the old flow stands still)
 n (points a way through each piece of a cell; round rooms: along each ray)  ntet (points a side of a tetrahedron, bodies tilted any way; 0: n - 2, at least 2)  steps or T (end)  h  load=fx,fy,fz,tx,ty,tz (then the solid is free)  ratio (solid's density over the fluid's)  V (start speeds)  still=1 (start in fluid at rest)  start=soft or sudden (fluid at rest; soft: speed sin^2(pi t/.8) up to t = .4, then 1)  push=1 (free scene: loads of free_load)  workers  follow=numbers or lift (controls)
Nothing is chosen by scene: lengths, reach, points and cuts follow the same rule for every body."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import resource
import sys

import numpy as np

import lean
import quick
import rule
import scenes
from lean import Ball, Box, Ring, Room, RoundRoom, least, lengths


def scene(name):
    b, r, d = name.split("-")
    s = scenes.scene(b + "-mid-b")
    s.update(name=name, rho=scenes.RHO[r] if r in scenes.RHO else float(r), dt=dict(scenes.DT, d=.0125)[d] if d in "abcd" else float(d))
    return s


def way(s, t):
    """way and speed of the scene's clock: told motion starts softly (sin^2 over T0 = .4) or at once"""
    T0 = .4
    if s.get("soft") and t < T0:
        return t / 2 - T0 / (2 * np.pi) * np.sin(np.pi * t / T0), np.sin(np.pi * t / T0 / 2) ** 2
    return (t - T0 / 2, 1.) if s.get("soft") else (t, 1.)


def rate(s, t):
    u, v = way(s, t)
    return v * np.concatenate(scenes.rate(s, u))


def free_load(rho, vol, half):
    """push of the free scene of the reference seat: until t = .4, x sin^2(pi t / .4); solid twice as dense as the fluid"""
    m, h = 2 * rho * vol, np.array(half)
    I = m / 3 * np.array([h[1] ** 2 + h[2] ** 2, h[0] ** 2 + h[2] ** 2, h[0] ** 2 + h[1] ** 2])
    P = np.concatenate([(m + rho * vol) * np.array([.9, .3, .1]), (I + .3 * rho * vol) * np.array([1.2, .9, 1.5])]) / .2
    return lambda t: P * (np.sin(np.pi * t / .4) ** 2 if t < .4 else 0.)


def solid(s, t):
    c, R = scenes.pose(s, way(s, t)[0])
    if s["body"]["kind"] == "ring":
        return Ring(c, s["body"]["half"], s["body"]["hole"], R)
    return Box(c, s["body"]["half"], R) if s["body"]["kind"] == "box" else Ball(c, s["body"]["rad"])


def witness(Base):
    """reading twice: the energy sum that the solve made least, asked again of the solved flow at `add` more points a side.
    Answer: 2 (change of that sum) / (force x speed), the share by which the force is likely too low."""
    class W(Base):
        def assemble(self, new, old=None, xold=None):
            q = super().assemble(new, old, xold)
            self.seen = new, old, xold, q[0], q[1], q[2], dict(self.info)
            return q

        def reading(self, al, FV, add=1):
            new, old, xold, K, M, r, info = self.seen
            tally, last, n, nt, c, cq = self.tally, self.last, self.n, self.ntet, self.cache, getattr(self, "cacheq", None)
            self.n, self.ntet = n + add, nt + add
            K2, M2, r2 = super().assemble(new, old, xold)[:3]
            self.n, self.ntet, self.tally, self.last = n, nt, tally, last
            self.info.clear()
            self.info.update(info)
            sym = lambda Z: float(2 * (self.x @ (Z @ self.x)) - Z.diagonal() @ self.x ** 2)
            J = .5 * self.mu * sym(K2 - K) + .5 * al * sym(M2 - M) - al * float((r2 - r) @ self.x)
            return 2 * J / FV if FV else 0.
    return W


def body_energy(m, rho):
    b, V = m.body, m.x[-6:]
    return .5 * rho * float(b.vol * V[:3] @ V[:3] + (np.trace(b.inertia()) * V[3:] @ V[3:] - V[3:] @ b.inertia() @ V[3:]))


def main():
    a = dict(rule="way", e=".25", sub="1", order="4", n="4", steps="0", h="1", load="", ratio="1", workers="4", T="0", fine="", wit="0", hole="1", nang="60", V="", still="0", follow="pull", start="", push="0", ntet="0", rise="4")
    name, out = sys.argv[1:3]
    for z in sys.argv[3:]:
        k, v = z.split("=")
        assert k in a, k
        a[k] = v
    s = scene(name)
    s["soft"] = a["start"] == "soft"
    a["still"] = "1" if a["start"] else a["still"]
    h, rho, dt, n = float(a["h"]), s["rho"], s["dt"], int(a["n"])
    steps = int(a["steps"]) or (int(round(float(a["T"]) / dt)) if float(a["T"]) else s["steps"])
    lean.HOLE = a["hole"] == "1"
    r = s["room"]
    room = Room(r["lo"], r["hi"]) if r["kind"] == "box" else RoundRoom(r["cen"], r["rad"])
    b0 = solid(s, 0.)
    two, e = a["rule"] == "way", float(a["e"])
    g = dt if not two or e == 1 else (1 - e) * dt / 2 if e else dt / 1.5      # the first solve's share of the step sets the thinnest layer
    kw = dict(mu=1., rho=rho, extra=(float(a["ratio"]) - 1) * rho, fields="ap", ntet=int(a["ntet"]) or (n if r["kind"] != "box" else max(2, n - 2)), n=n, reach=1.5, gs=2, tensor=1 if r["kind"] == "box" and s["body"]["kind"] == "ring" else 2, inward=True, rise=int(a["rise"]), fine=tuple(float(v) for v in a["fine"].split(",")) if a["fine"] else (), nang=int(a["nang"]),
              layers=lengths(1., rho / g, h, least=least(b0, h)), sub=int(a["sub"]), workers=int(a["workers"]))
    kind = [witness(c) for c in (rule.March, rule.Base)]
    m = kind[0](room, b0, h, e=float(a["e"]), follow=a["follow"], order=int(a["order"]), **kw) if two else kind[1](room, b0, h, carry=a["rule"], **kw)
    V0 = np.array([float(v) for v in a["V"].split(",")]) if a["V"] else rate(s, 0.)
    q = rule.March.rest(m, b0, V0)
    print("rest", np.round(q["fluid"], 5), {k: v for k, v in m.info.items()}, flush=True)
    if a["wit"] != "0":
        print("witness, rest: %.5f" % m.reading(0., np.array(q["fluid"]) @ V0, int(a["wit"])), flush=True)
    if a["still"] == "1":
        m.x[:-6] = 0.
        m.x[-6:] = 0.
        m.last, q["fluid"] = 0., [0.] * 6
        V0 = np.zeros(6)
    F = np.array([float(v) for v in a["load"].split(",")]) if a["load"] else None
    if a["push"] == "1":
        F = free_load(rho, b0.vol, b0.half)
    rows = [dict(t=0., F=q["fluid"], V=V0.tolist(), c=b0.c.tolist(), R=b0.R.tolist(), S=q["S"], D=q["loss"], K=.5 * rho * m.last)]
    keep = []
    e = (m.e or 1 / 16) if two else 1.
    big = np.prod(room.hi - room.lo) if not room.round else 4 / 3 * np.pi * room.ball.a ** 3
    P = scenes.probes(s)
    for i in range(1, steps + 1):
        for k in quick.CLK:
            quick.CLK[k] = 0.
        t = (i - 1) * dt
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
        if len(q) == 2:                                 # the step's force: the two solves' forces by their shares, dated at the middle
            w["force"] = ((1 - e) * np.array(q["first"]["fluid"]) + e * np.array(q["last"]["fluid"])).tolist()
            w["when"] = t + dt / 2
            print("    step's force at %.4f" % w["when"], np.round(w["force"], 4), flush=True)
        if a["wit"] != "0" and i in (1, 2, steps // 2, steps):
            z = w["last"]
            w["witness"] = m.reading(rho / (dt if len(q) == 1 else e * dt), np.array(z["fluid"]) @ np.array(z["V"]), int(a["wit"]))
            print("    witness %.5f" % w["witness"], flush=True)
        rows.append(w)
        keep.append([w["t"], *(w["force"] if "force" in w else w["last"]["fluid"]), *w["last"]["V"], *w["c"], w["last"]["K"], body_energy(m, float(a["ratio"]) * rho), float(w["too few points"])])
        z = np.array(keep)
        np.savez(out.replace(".json", ".npz"), t=z[:, 0], F=z[:, 1:4], T=z[:, 4:7], V=z[:, 7:10], w=z[:, 10:13], c=z[:, 13:16], K=z[:, 16], Kb=z[:, 17], warn=z[:, 18])
        json.dump(dict(args=a, scene=name, layers=m.arg["layers"], rows=rows), open(out, "w"), default=float)


if __name__ == "__main__":
    main()
