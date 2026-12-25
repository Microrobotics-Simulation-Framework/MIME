"""Arms: python run.py --case box --n 1 2 4 --arm "sing=2,rho=1" "levels=12,r0=2" --out out/x.jsonl"""
import argparse, json, time, numpy as np, zk


def body(case, wk="rf", sx=0.0, sy=0.0):
    if case == "box":
        return zk.Body("rect", 0.05 + sx, -0.08 + sy, 1.0, 1.0, 0.3, 4.0, wk)
    if case == "near":      # one corner 0.25 from the wall
        d = 3.75 - np.sqrt(2.0); an = 0.3 + np.pi / 4
        return zk.Body("rect", d * np.cos(an) + sx, d * np.sin(an) + sy, 1.0, 1.0, 0.3, 4.0, wk)
    if case == "fin":
        return zk.Body("rect", 0.05 + sx, -0.08 + sy, 1.0, 0.1, 0.3, 4.0, wk)
    if case == "disc":
        return zk.Body("disc", 0.05 + sx, -0.08 + sy, 1.0, 1.0, 0.0, 4.0, wk)
    if case.startswith("wavy"):     # wavy:m:eps  radius 1 + eps cos(m theta) in a wall of radius 1.25
        _, m, e = case.split(":")
        b = zk.Body("wavy", 0.02, -0.03, 1.0, float(e), 0.3, 1.25, wk)
        b.m = int(m); b.sub = min(2 * np.pi / int(m) / 40, 0.005)
        return b
    if case.startswith("rd"):       # rd:radius  smooth disc in the same wall (envelopes and mean line)
        return zk.Body("disc", 0.02, -0.03, float(case.split(":")[1]), 1.0, 0.0, 1.25, wk)
    raise ValueError(case)


def parse(a):
    kw = {}
    for it in a.split(","):
        if not it or it == "plain":
            continue
        k, v = it.split("=")
        kw[k] = v if k in ("win", "wk") else (int(v) if k in ("sing", "levels", "ng", "qd", "cm", "wc", "wm", "bc") else float(v))
    return kw


def one(case, n, arm, sx=0.0, sy=0.0):
    """sx, sy: shift of the lattice (the body and the wall stay)."""
    kw = parse(arm)
    wk = kw.pop("wk", "rf")
    t = time.time()
    R, o = zk.solve(body(case, wk), n, ox=0.13 / n + sx, oy=0.29 / n + sy, **kw)
    o.update(case=case, arm=arm, sx=sx, sy=sy, R=[R[0, 0], R[1, 1], R[2, 2], R[0, 1], R[0, 2], R[1, 2]], sec=time.time() - t)
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case"); ap.add_argument("--n", type=int, nargs="+"); ap.add_argument("--arm", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--scan", type=float, nargs=3, default=None, help="start, stop (cells), count: shift the lattice along 0.7 rad")
    ap.add_argument("--line", type=float, default=None, help="offsets (cells) about a corner crossing a lattice line")
    a = ap.parse_args()
    with open(a.out, "a") as f:
        for n in a.n:
            for arm in a.arm:
                if a.scan is not None:
                    for s in np.linspace(a.scan[0], a.scan[1], int(a.scan[2])):
                        o = one(a.case, n, arm, s / n * np.cos(0.7), s / n * np.sin(0.7)); o["s"] = s
                        f.write(json.dumps(o) + "\n"); f.flush()
                elif a.line is not None:
                    b0 = body(a.case)
                    x = b0.corners[0][0]
                    k = np.ceil((x - 0.13 / n) * n)
                    sx0 = x - (0.13 / n + k / n)        # lattice shifted: corner 0 exactly on a lattice line
                    for m in (-2, -1, 1, 2):
                        o = one(a.case, n, arm, sx0 + m * a.line / n, 0.0); o["s"] = m
                        f.write(json.dumps(o) + "\n"); f.flush()
                else:
                    o = one(a.case, n, arm)
                    f.write(json.dumps(o) + "\n"); f.flush()
                    print(case := a.case, n, arm, o["R"][:3], o["unknowns"], o["per_level"], "%.1fs" % o["sec"], flush=True)
