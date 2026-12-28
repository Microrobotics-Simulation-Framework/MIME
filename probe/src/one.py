"""One instant: rest, then one step at rho/dt, the matrix solved directly and by the fast solver, seven loads (old flow, six motions).
python one.py OUT.json SCENE h al key=value ...   scene: small, plate, rod, box, slant; al 0: rest only"""
import json
import os
import resource
import sys
import time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import scipy.linalg                                            # noqa: loads its library before the limits below

import quick
from lean import Ball, Box, Room, RoundRoom, least, lengths, rot

a = dict(n="4", tol="1e-12", most="60", threads="4", ridge="1e-9", wide="3", stride="2", film="1.5", by="place", coarse="1", solver="both", fine="", vx="1", dt=".05", single="0", mode="turn", drop="0")
out, name, h, al = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
for q in sys.argv[5:]:
    k, v = q.split("=")
    assert k in a, k
    a[k] = v
S4, S8 = (4, 4, 4), (8, 6, 6)
room, c, half, ang = dict(
    small=(S4, (1.93, 2.07, 1.9), (.8, .6, .5), 0), plate=(S4, (1.93, 2.07, .4), (.8, .6, .3), 0), turned=(S4, (1.93, 2.07, 1.9), (.8, .6, .5), 30),
    rod=(S4, (1.93, 2.07, 1.9), (.8, .06, .06), 0), sheet=(S4, (1.93, 2.07, 1.9), (.8, .6, .03), 0),
    room2=((16, 12, 12), (6.4, 6.07, 5.9), (1., .8, .6), 0), room3=((24, 18, 18), (10.4, 9.07, 8.9), (1., .8, .6), 0), room4=((36, 30, 30), (16.4, 15.07, 14.9), (1., .8, .6), 0),
    room5=((60, 60, 60), (30.4, 30.07, 29.9), (1., .8, .6), 0),
    tilted=(S4, (1.93, 2.07, 1.9), (.8, .6, .5), 35), ball=(3., (2.2, 3.05, 2.9), 1., 0), ballsmall=(2., (1.9, 2.05, 1.95), .7, 0),
    tiny=((3, 3, 3), (1.46, 1.54, 1.42), (.5, .4, .35), 0),
    box=(S8, (2.4, 3.07, 2.9), (1., .8, .6), 0), slant=(S8, (2.55, 2.2, 2.9), (1., .8, .6), 30))[name]
R = rot((1, 2, 3) if name == "tilted" else (0, 0, 1), np.radians(ang))
round_ = name[:4] == "ball"
b = Ball(c, half) if round_ else Box(c, half, R)
March = quick.use()
nt = int(a["threads"])
m = March(RoundRoom((room,) * 3, room) if round_ else Room((0, 0, 0), room), b, h, rho=0., n=int(a["n"]), ntet=4, reach=1.5, **({} if round_ or name == "tilted" else dict(tensor=2)), gs=2, inward=True, workers=nt,
          layers=lengths(1.0, al, h, least=least(b, h)), **(dict(fine=eval(a["fine"])) if a["fine"] else {}))
m.solver, m.tol, m.most = a["solver"], float(a["tol"]), int(a["most"])
m.drop = a["drop"] == "1"
m.how = dict(mode=a["mode"], single=a["single"] == "1", ridge=float(a["ridge"]), wide=int(a["wide"]), stride=int(a["stride"]), film=float(a["film"]), by=a["by"], coarse=a["coarse"] == "1")
V = np.array([float(a["vx"]), 0, 0, 0, 0, 0]) if not ang else np.r_[R[:, 0], 0, 0, 0]
rows = {}
for tag in ["rest"] + (["step"] if al else []):
    t = time.time()
    if tag == "step":
        m.rho = al * float(a["dt"])
        b = b.at(b.c + V[:3] * float(a["dt"]), R)
    r = m.step(b, float(a["dt"]) if tag == "step" else None, V=V)
    r["mem"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    r["wall"] = time.time() - t
    rows[tag] = r
    if "hist" not in r:
        print("direct only", name, tag, {k: r[k] for k in ("unknowns", "nnz", "t_setup", "t_direct", "factor_GB", "mem")}, np.diag(np.array(r["S"])), flush=True)
        json.dump(rows, open(out, "w"))
        continue
    H = np.array(r.pop("hist"))
    r["hist"] = H.tolist()
    print(name, h, al, tag, "unknowns", r["unknowns"], "nnz half %.1f M" % (r["nnz"] / 1e6), "patches", r["patches"], "kinds", r["kinds"], "%.1f GB" % r["patch_GB"], r["big"], r["extra"], "coarse", r["coarse"],
          "| set %.0f full %.1f direct %.1f make %.1f fast %.1f mem %.1f" % (r["t_setup"], r["t_full"], r.get("t_direct", 0), r["t_make"], r["t_fast"], r["mem"]),
          "\n  S", np.round(np.diag(np.array(r["S"])), 3), "steps to stop", r["steps"], flush=True)
    if H.shape[1] == 3:
        f = lambda c, x: [int(np.argmax(H[:, c, j] < x)) if (H[:, c, j] < x).any() else -1 for j in range(7)]
        r["to"] = {"m%g" % x: f(0, x) for x in (1e-4, 1e-6, 1e-8)} | {"e%g" % x: f(1, x) for x in (1e-6, 1e-8)} | {"f.001": [next((i for i in range(len(H)) if (H[i:, 2, j] < 1e-3).all()), -1) for j in range(7)]}
        r["at"] = {"m%g" % x: [float(H[i, 2, j]) if i >= 0 else -1 for j, i in enumerate(f(0, x))] for x in (1e-4, 1e-6, 1e-8)}
        print("  steps", r["to"], "\n  force left at the stop", r["at"], flush=True)
    json.dump(rows, open(out, "w"))
    a["fine"] = a["fine"]
