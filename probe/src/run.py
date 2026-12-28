"""Moving solids near a wall, near each other, and a finned screw in a tube of about its own width.
python run.py rest SCENE OUT.npz key=value ...     slow flow: force and torque on the fluid for all unit motions
python run.py march SCENE OUT.npz key=value ...    fluid at rest (screw: slow flow) at t = 0, then steps
SCENE: ball (one ball in a round room of radius 3, gap to the wall along `dir`), pair (two equal balls, middle of the gap `mid` from the room's middle), box2 (two level boxes in a box room), screw.
keys: rho dt T (end) steps  gap (at the start)  end (gap at which a told march stops)  dir=x,y,z  speed  start=soft|sudden (soft: speed x sin^2(pi t / .8) until .4)  load (free balls: push along the way each) ratio (solid over fluid density)
 angle (screw, degrees)  p (fin's shape)  h n nang nt e order workers  again (second reading: 0 never, 1 first and last, 2 always)  carry=0 (control: old flow stands still)  fade  save=FILE load0=FILE (go on from a saved state)
 off=x,y,z (the lattice's shift in cells)  box2: gap between the sides, shift along the way at the start."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import time

import numpy as np

import many
import quad
import travel
from lean import least, lengths

A = dict(rho="0", dt=".05", T="0", steps="0", gap=".9", end=".1", dir="0,0,1", speed="1", start="soft", load="0", ratio="2", angle="0", p="4", h="1", n="3", nang="60", nt="64", e=".25", order="4", workers="4", again="1",
         carry="1", fade="1", save="", load0="", off="0,0,0", shift="1.6", flat="0", long="3", tube="2", R="3", rise="4")


def vec(s):
    return np.array([float(v) for v in s.split(",")])


def way(t, soft, T0=.4):
    if soft and t < T0:
        return t / 2 - T0 / (2 * np.pi) * np.sin(np.pi * t / T0), np.sin(np.pi * t / T0 / 2) ** 2
    return (t - T0 / 2, 1.) if soft else (t, 1.)


SCREW = dict(r0=.6, a=1.1, p=4, pitch=3., l=3.)


class Scene:
    """room, solids at t = 0, told(t) -> (solids, speeds), points."""

    def __init__(self, kind, a):
        g, s, n = float(a["gap"]), float(a["speed"]), vec(a["dir"])
        n = n / np.linalg.norm(n)
        soft = a["start"] == "soft"
        if kind in ("ball", "pair"):
            R = float(a["R"])
            C = np.full(3, R)
            self.room = many.Round(C, R)
            self.d = [n] if kind == "ball" else [n, -n]
            at = [C + n * (R - 1 - g)] if kind == "ball" else [C - n * (1 + g / 2), C + n * (1 + g / 2)]
            self.bodies = [many.Ball(c, 1.) for c in at]
            self.points = many.Rays(int(a["nang"]), a["flat"] == "1")
            self.told = lambda t: ([b.at(b.c + way(t, soft)[0] * s * d, b.R) for b, d in zip(self.bodies, self.d)], np.array([np.r_[way(t, soft)[1] * s * d, 0, 0, 0] for d in self.d]))
            self.load = np.array([np.r_[float(a["load"]) * d, 0, 0, 0] for d in self.d])
            self.gap = lambda t: g - way(t, soft)[0] * s
        elif kind == "box2":                            # two boxes passing at gap `gap` between their sides; places as in the other seat's scenes, `shift` along the way
            self.room = many.BoxRoom((0, 0, 0), (8, 6, 6))
            t0 = float(a["shift"])
            self.d = [np.array([1., 0, 0]), np.array([-1., 0, 0])]
            self.bodies = [many.Box((4 - t0, 1.93, 2.9), (1., .8, .6)), many.Box((4 + t0, 1.93 + 1.4 + g, 3.2), (.8, .6, .7))]
            self.points = many.Bricks()
            self.told = lambda t: ([b.at(b.c + way(t, soft)[0] * s * d, b.R) for b, d in zip(self.bodies, self.d)], np.array([np.r_[way(t, soft)[1] * s * d, 0, 0, 0] for d in self.d]))
            self.gap = lambda t: g
        elif kind == "screw":
            q = dict(SCREW, p=int(a["p"]), l=float(a["long"]))
            C = np.array([.5 + float(a["tube"]), .5 + float(a["tube"]), .5 + float(a["tube"]) + q["l"]]) + (np.array([-.5, -.5, -.5]) if a["R"] == "aligned" else 0)
            self.room = many.Round(C, float(a["tube"]), q["l"])
            w = np.radians(float(a["angle"]))
            turn = lambda t: travel.spin(np.array([0, 0, w + s * t]))
            self.bodies = [many.Screw(C, turn(0), q)]
            self.points = many.Axis(int(a["nt"]))
            self.told = lambda t: ([self.bodies[0].at(C, turn(t))], np.array([[0, 0, 0, 0, 0, s]]))
            self.gap = lambda t: .3
        else:
            raise ValueError(kind)
        self.kind = kind


def flow(space, x):
    """screw: mean over |z| < 1.5 of the flow through the ring 1.7 < r < 2, sign changed."""
    z, wz = np.polynomial.legendre.leggauss(12)
    r, wr = np.polynomial.legendre.leggauss(10)
    r, wr = 1.85 + .15 * r, .15 * wr
    th = 2 * np.pi * (np.arange(64) + .5) / 64
    Z, B, T = np.meshgrid(1.5 * z, r, th, indexing="ij")
    W = (wz[:, None, None] / 2 * (wr * r)[:, None] * np.full(64, 2 * np.pi / 64)).ravel()
    X = np.stack([B * np.cos(T), B * np.sin(T), Z], -1).reshape(-1, 3) + space.room.c
    return -W @ space.velocity(X, x)[0][:, 2]


def main():
    mode, kind, out = sys.argv[1:4]
    a = dict(A)
    for z in sys.argv[4:]:
        k, v = z.split("=")
        assert k in a, k
        a[k] = v
    f = lambda k: float(a[k])
    s = Scene(kind, a)
    rho, dt, h, e = f("rho"), f("dt"), f("h"), f("e")
    quad.RISE = int(a["rise"])
    b0 = s.bodies[0]
    g = (1 - e) * dt / 2 if a["carry"] == "1" else dt
    march = mode == "march"
    off = vec(a["off"]) if kind != "screw" else s.room.lo / h
    L = lengths(1., rho / g, h, least=min(least(b, h) for b in s.bodies))
    m = many.March(s.room, s.bodies, h, s.points, mu=1., rho=rho, ratio=f("ratio"), e=e, order=int(a["order"]), layers=L, off=off, n=int(a["n"]), workers=int(a["workers"]), fade=a["fade"] == "1", carry=a["carry"] == "1")
    V0 = s.told(0.)[1]
    if kind != "screw":
        V0 = np.array([np.r_[d, 0, 0, 0] for d in s.d])
    t0 = time.time()
    q = m.rest(s.bodies, V0)
    show = lambda q: "pts %d lots %d unk %d big %d nnz %.1fM vol %.0e set %.0f solve %.0f mem %.1f" % (q["points"], q["lots"], q["unknowns"], q["biggest"], q["nnz"] / 1e6, q["volume"], q["t_setup"], q["t_solve"], many.memory())
    print("rest gap %.4f layers %s F %s" % (q["gap"], np.round(L, 4), np.round(q["fluid"], 4).tolist()), show(q), {k: round(v) for k, v in many.TICK.items()}, flush=True)
    if kind == "screw":
        print("torque %.4f thrust %.4f flow %.5f" % (q["fluid"][0, 5], q["fluid"][0, 2], flow(m.space, m.x)), flush=True)

    def second():
        z = m.witness()
        print("    read again with one more point: loss %+.2e, motion energy %+.2e, energy of the solve %+.2e%s" % (*z, "   TOO FEW POINTS" if abs(z[2]) > .01 else ""), flush=True)
        return z[2]
    w = second() if a["again"] != "0" else np.nan
    first = dict(S=q["S"], c0=np.array([b.c for b in s.bodies]), R0=np.array([b.R for b in s.bodies]), layers=np.array(L), rest_loss=q["loss"], witness=w, args=np.array(sorted(a.items())))
    if kind == "screw":
        first["flow0"] = flow(m.space, m.x)
    if not march:
        np.savez(out, sec=time.time() - t0, points=q["points"], unknowns=q["unknowns"], mem=many.memory(), **first)
        return
    free = f("load") != 0
    if kind != "screw":
        m.still()
    keep, i0 = {}, 0
    if a["load0"]:
        z = np.load(a["load0"])
        i0 = int(z["i"])
        m.space = many.Space(s.room, [b.at(c, R) for b, c, R in zip(s.bodies, z["c"], z["R"])], **m.arg)
        m.x, m.y, m.last = np.zeros(m.space.n), np.zeros((m.space.nf, 6 * m.space.nb)), float(z["last"])
        m.x[z["k"]], m.y[z["k"][z["k"] < m.space.nf]] = z["x"], z["y"]
    steps = int(a["steps"]) or int(round(f("T") / dt)) or 10 ** 6
    i, warned = i0, 0
    while i < i0 + steps if a["steps"] != "0" else i < steps:
        t = i * dt
        gap = m.room.gap(m.space.bodies[0]) if kind not in ("pair", "box2") else many.apart(*m.space.bodies)
        if kind != "screw" and not free and s.gap(t + dt) < f("end") - 1e-9:
            break
        V = m.x[m.space.nf:].reshape(-1, 6)
        run = dt * np.linalg.norm(V[0, :3] - (V[1, :3] if kind == "pair" else 0)) if free else s.gap(t) - s.gap(t + dt) if kind in ("ball", "pair") else dt * f("speed") * (1.7 if kind == "screw" else 2)
        long = run > .5 * gap
        if long:
            print("    STEP TOO LONG FOR THE GAP: way %.3f, gap %.3f%s" % (run, gap, ": stopped" if free else ""), flush=True)
            if free:
                break
        many.TICK.clear()
        t1 = time.time()
        r = m.go(dt, None if free else (lambda u: s.told(t + u)), s.load if free else None)
        i += 1
        sec = time.time() - t1
        z = r["last"]
        F = (1 - e) * r["first"]["fluid"] + e * z["fluid"] if "first" in r else z["fluid"]
        few = max(abs(q["T"]) for q in r.values()) > .01 * dt * z["loss"]
        if few:
            print("    TOO FEW POINTS OR SUB-STEPS: carrying alone changed the energy by over 1 % of the rubbing", flush=True)
        gap = m.room.gap(m.space.bodies[0]) if kind not in ("pair", "box2") else many.apart(*m.space.bodies)
        rb = f("ratio") * rho
        Kb = sum(.5 * rb * (b.vol * v[:3] @ v[:3] + np.trace(b.inertia()) * v[3:] @ v[3:] - v[3:] @ b.inertia() @ v[3:]) for b, v in zip(m.space.bodies, z["V"]))
        print("%3d t %.4f gap %.4f F %s | end F %s V %s K %.6g D %.6g T/K %s lost/(D dt) %.1e" % (i, i * dt, gap, np.round(F, 4).tolist(), np.round(z["fluid"], 4).tolist(), np.round(z["V"], 4).tolist() if free else "", z["K"], z["loss"],
              " ".join("%+.0e" % (q["T"] / max(q["K"], 1e-300)) for q in r.values()), sum(q["lost"] for q in r.values()) / z["loss"] / dt), show(z), "step %.0f s" % sec, {k: round(v) for k, v in many.TICK.items()}, flush=True)
        row = dict(t=i * dt, F=F, Fend=z["fluid"], V=z["V"], c=np.array([b.c for b in m.space.bodies]), R=np.array([b.R for b in m.space.bodies]), gap=gap, K=z["K"], Kb=Kb, D=z["loss"], warn=float(few or long), sec=sec, mem=many.memory(), unknowns=z["unknowns"], points=z["points"], vol=z["volume"], T=max(abs(q["T"]) for q in r.values()))
        if kind == "screw":
            row["flow"] = flow(m.space, m.x)
            print("    torque %.4f thrust %.4f flow %.5f" % (F[0, 5], F[0, 2], row["flow"]), flush=True)
        if a["again"] == "2":
            row["again"] = second()
        for k, v in row.items():
            keep.setdefault(k, []).append(v)
        np.savez(out, **first, **{k: np.array(v) for k, v in keep.items()})
        if a["save"]:
            k = np.nonzero(m.x)[0]
            np.savez_compressed(a["save"], i=i, c=row["c"], R=row["R"], last=m.last, k=k, x=m.x[k], y=m.y[k[k < m.space.nf]])
    if a["again"] == "1" and keep:
        np.savez(out, **first, last_witness=second(), **{k: np.array(v) for k, v in keep.items()})


if __name__ == "__main__":
    main()
