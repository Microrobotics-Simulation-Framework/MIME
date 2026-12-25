"""Cases for the stream-function model: films of several kinds. One JSON line a lattice."""
import sys, json, time, argparse, numpy as np
from zc import *


def build(case, g, wk="dist"):
    """Returns geo, dict of named unit motions (vectors over the twist columns), lubrication value or None."""
    lub = {}
    if case == "ecc":                       # one disc (a = 1) in a circular wall (R = 2), film at the bottom
        R, a = 2.0, 1.0; cy = -(R - a - g)
        geo = Geo([CircWall(R), Disc(0.0, cy, a, 1, wk)], (-R, R, -R, R), {1: (0.0, cy)})
        mot = {"squeeze": [0, -1, 0], "slide": [1, 0, 0], "spin": [0, 0, 1]}
        Re = 1 / (1 / a - 1 / R); lub["squeeze"] = 3 * np.sqrt(2) * np.pi * (Re / g)**1.5
    elif case == "conc":                    # concentric, R = 1 + g: exact reference, also with the mass term
        R, a = 1.0 + g, 1.0
        geo = Geo([CircWall(R), Disc(0.0, 0.0, a, 1, wk)], (-R, R, -R, R), {1: (0.0, 0.0)})
        mot = {"move": [1, 0, 0]}
    elif case == "eccob":                   # the same, film at 30 degrees below the x axis
        R, a = 2.0, 1.0; be = -np.pi / 6; d = R - a - g
        cx, cy = d * np.cos(be), d * np.sin(be)
        geo = Geo([CircWall(R), Disc(cx, cy, a, 1, wk)], (-R, R, -R, R), {1: (cx, cy)})
        mot = {"squeeze": [np.cos(be), np.sin(be), 0], "slide": [-np.sin(be), np.cos(be), 0], "spin": [0, 0, 1]}
        Re = 1 / (1 / a - 1 / R); lub["squeeze"] = 3 * np.sqrt(2) * np.pi * (Re / g)**1.5
    elif case == "two":                     # two discs (a = 0.6) in a circular wall, film between the discs (horizontal)
        R, a = 2.0, 0.6; c = a + g / 2
        geo = Geo([CircWall(R), Disc(0.0, -c, a, 1, wk), Disc(0.0, c, a, 2, wk)], (-R, R, -R, R), {1: (0.0, -c), 2: (0.0, c)})
        mot = {"squeeze": [0, 1, 0, 0, 0, 0], "slide": [1, 0, 0, 0, 0, 0], "spin": [0, 0, 1, 0, 0, 0],
               "both": [0, 1, 0, 0, 1, 0]}
        lub["squeeze"] = 3 * np.sqrt(2) * np.pi * ((a / 2) / g)**1.5
    elif case == "twofix":                  # as two, but disc 2 belongs to the fixed wall piece (no constant of its own)
        R, a = 2.0, 0.6; c = a + g / 2
        geo = Geo([CircWall(R), Disc(0.0, -c, a, 1, wk), Disc(0.0, c, a, 0, wk)], (-R, R, -R, R), {1: (0.0, -c)})
        mot = {"squeeze": [0, 1, 0], "slide": [1, 0, 0], "spin": [0, 0, 1]}
    elif case == "one":                     # disc 1 of two alone, same place
        R, a = 2.0, 0.6; c = a + g / 2
        geo = Geo([CircWall(R), Disc(0.0, -c, a, 1, wk)], (-R, R, -R, R), {1: (0.0, -c)})
        mot = {"squeeze": [0, 1, 0], "slide": [1, 0, 0], "spin": [0, 0, 1]}
    elif case == "three":                   # disc 1 between the wall (below) and disc 2 (above): two films in a row
        R, a = 2.0, 0.6; c1 = -(R - a - g); c2 = c1 + 2 * a + g
        geo = Geo([CircWall(R), Disc(0.0, c1, a, 1, wk), Disc(0.0, c2, a, 2, wk)], (-R, R, -R, R), {1: (0.0, c1), 2: (0.0, c2)})
        mot = {"squeeze": [0, -1, 0, 0, 0, 0], "slide": [1, 0, 0, 0, 0, 0], "spin": [0, 0, 1, 0, 0, 0]}
    elif case in ("elt", "els"):            # ellipse (1.2 x 0.5): tip (elt) or side (els) near the bottom of the wall
        R, A, B = 2.0, 1.2, 0.5
        if case == "elt":
            cy = -(R - A - g); ang = np.pi / 2; rt = B * B / A
        else:
            cy = -(R - B - g); ang = 0.0; rt = A * A / B
        geo = Geo([CircWall(R), Ellipse(0.0, cy, A, B, ang, 1)], (-R, R, -R, R), {1: (0.0, cy)})
        mot = {"squeeze": [0, -1, 0], "slide": [1, 0, 0], "spin": [0, 0, 1]}
        Re = 1 / (1 / rt - 1 / R); lub["squeeze"] = 3 * np.sqrt(2) * np.pi * (Re / g)**1.5
    elif case in ("flat", "fin", "corner", "boxdisc"):
        L = 1.0
        walls = [Line(-L, 0, 1, 0), Line(L, 0, -1, 0), Line(0, -L, 0, 1), Line(0, L, 0, -1)]
        if case == "flat":                  # rectangle 1.0 x 0.4, its flat end at gap g over the bottom wall
            hw, ht = 0.5, 0.4; yb = -L + g
            V = [(-hw, yb), (hw, yb), (hw, yb + ht), (-hw, yb + ht)]
            geo = Geo(walls + [Poly(V, 1)], (-L, L, -L, L), {1: (0.0, yb + ht / 2)}, ybreaks=(yb, yb + ht))
            mot = {"squeeze": [0, -1, 0], "slide": [1, 0, 0]}
            lub["squeeze"] = (2 * hw)**3 / g**3; lub["slide"] = 2 * hw / g
        elif case == "fin":                 # thin fin 0.1 x 0.8, tip at gap g over the bottom wall
            hw, ht = 0.05, 0.8; yb = -L + g
            V = [(-hw, yb), (hw, yb), (hw, yb + ht), (-hw, yb + ht)]
            geo = Geo(walls + [Poly(V, 1)], (-L, L, -L, L), {1: (0.0, yb + ht / 2)}, ybreaks=(yb, yb + ht))
            mot = {"squeeze": [0, -1, 0], "slide": [1, 0, 0]}
        elif case == "corner":              # disc (a = 0.5) at gap g from two walls of a square box turned by 45 degrees
            a = 0.5; c = (L - a - g) * np.sqrt(2.0); q = np.sqrt(0.5); D = L * np.sqrt(2.0)
            walls = [Line(-D, 0, q, -q), Line(-D, 0, q, q), Line(D, 0, -q, q), Line(D, 0, -q, -q)]
            geo = Geo(walls + [Disc(0.0, -c, a, 1, wk)], (-D, D, -D, D), {1: (0.0, -c)})
            mot = {"squeeze": [0, -1, 0], "slide": [1, 0, 0], "spin": [0, 0, 1], "down": [q, -q, 0]}
        else:                               # disc (a = 0.5) over the bottom wall of the box: control for flat
            a = 0.5; cy = -L + a + g
            geo = Geo(walls + [Disc(0.0, cy, a, 1, wk)], (-L, L, -L, L), {1: (0.0, cy)})
            mot = {"squeeze": [0, -1, 0], "slide": [1, 0, 0], "spin": [0, 0, 1]}
            lub["squeeze"] = 3 * np.sqrt(2) * np.pi * (a / g)**1.5
    else:
        raise ValueError(case)
    return geo, mot, lub


def run(case, g, ninv, kind="herm", lift=True, alpha=0.0, wk="dist", x0=0.013, y0=0.007, ng=6, full=False, k1=4.0, ky=0.34):
    t = time.time()
    geo, mot, lub = build(case, g, wk)
    m = Model(geo, 1.0 / ninv, x0=x0, y0=y0, kind=kind, lift=lift, alpha=alpha, ng=ng, k1=k1, ky=ky)
    m.assemble(); S, info = m.solve(full=full)
    out = {"case": case, "g": g, "ninv": ninv, "kind": kind, "lift": lift, "alpha": alpha, "wk": wk, "x0": x0, "y0": y0,
           "ng": ng, "k1": k1, "ky": ky, "npts": int(len(m.X)), "area": float(m.Wt.sum()), "info": info, "sec": round(time.time() - t, 1)}
    for k, v in mot.items():
        v = np.array(v, float); out["F_" + k] = float(v @ S @ v)
    for k, v in lub.items():
        out["lub_" + k] = float(v)
    if case == "conc":
        from ref import exact
        out["exact_move"] = exact(1.0, 1.0 + g, alpha, nr=800)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case"); ap.add_argument("--g", type=float, nargs="+"); ap.add_argument("--ninv", type=int, nargs="+")
    ap.add_argument("--kind", nargs="+", default=["herm"]); ap.add_argument("--nolift", action="store_true")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.0]); ap.add_argument("--wk", default="dist")
    ap.add_argument("--x0", type=float, default=0.013); ap.add_argument("--y0", type=float, default=0.007)
    ap.add_argument("--ng", type=int, default=6); ap.add_argument("--full", action="store_true"); ap.add_argument("--out")
    ap.add_argument("--k1", type=float, default=4.0); ap.add_argument("--ky", type=float, default=0.34)
    a = ap.parse_args()
    f = open(a.out, "w") if a.out else sys.stdout
    for g in a.g:
        for al in a.alpha:
            for kind in a.kind:
                for n in a.ninv:
                    o = run(a.case, g, n, kind, not a.nolift, al, a.wk, a.x0, a.y0, a.ng, a.full, a.k1, a.ky)
                    f.write(json.dumps(o) + "\n"); f.flush()
