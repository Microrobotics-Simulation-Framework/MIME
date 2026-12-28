"""Slow-flow truth by a boundary integral (bi.py) for rods, square rings and a round ring, in the closed room or in open fluid. Independent of the lattice form.
python bir.py OUT.json SCENE t,t,.. p fine [open]     six motions, force and torque about the body's centre, at the poses of times t
python bir.py OUT.json torus:R:r 0 p fine open         a round ring, axis z, for the published formulas"""
import json, sys, time
import numpy as np
import bi, scenes

out, name, ts, p, fine = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
opened = len(sys.argv) > 6


def marks(h, a, f):
    """intervals on [-h, h]: grow by 3 from the ends, first a/2, the end ones graded to the edge; fine: each cut in f"""
    q, s = [0.0], a / 2
    while q[-1] + s < h * .62:
        q.append(q[-1] + s); s *= 2.5
    t = [-h + v for v in q] + ([0.0] if h - q[-1] > .8 * s / 2.5 else []) + [h - v for v in q[::-1]]
    t = np.unique(np.concatenate([np.linspace(u, v, f + 1) for u, v in zip(t[:-1], t[1:])]))
    return bi.ints(list(t), 4, 4)


def rod(c, half, R, f):
    w = bi.Wall(0, float(min(half)))
    a = 2 * float(min(half))
    I = [marks(h, a, f) if h > 1.2 * a else bi.cuts(-h, h, 2 * f, 4, 4) for h in half]
    face(w, c, half, R, I)
    w.dist = lambda X: bi.d_box(X, np.asarray(c), np.asarray(half), R)
    return w


def face(w, c, half, R, I):
    for d in range(3):
        i, j = (d + 1) % 3, (d + 2) % 3
        for s in (-1, 1):
            o = s * R[:, d]
            for a in I[i]:
                for b in I[j]:
                    w.put(2, c + s * half[d] * R[:, d], np.column_stack([R[:, i], R[:, j], R[:, d]]), (), a, b, lambda X, o=o: o)


def ring(c, half, g, R, f):
    a, _, t = half
    w = bi.Wall(0, t)
    z = bi.cuts(-t, t, 2 * f, 4, 4)
    long_ = bi.cuts(-a, -g, 2 * f, 4, 3) + bi.cuts(-g, g, 2 * f, 3, 3) + bi.cuts(g, a, 2 * f, 3, 4)
    inn = bi.cuts(-g, g, 2 * f, 2, 2)
    bar = [bi.cuts(-a, -g, 2 * f, 4, 4), bi.cuts(-g, g, 2 * f, 3, 3), bi.cuts(g, a, 2 * f, 4, 4)]
    E = lambda i, j, k: np.column_stack([R[:, i], R[:, j], R[:, k]])
    for s in (-1, 1):
        for x in (0, 1):
            y = 1 - x
            for q in z:
                for l in long_:
                    w.put(2, c + s * a * R[:, x], E(y, 2, x), (), l, q, lambda X, o=s * R[:, x]: o)
                for l in inn:
                    w.put(2, c + s * g * R[:, x], E(y, 2, x), (), l, q, lambda X, o=-s * R[:, x]: o)
        for i in range(3):
            for j in range(3):
                if (i, j) != (1, 1):
                    for u in bar[i]:
                        for v in bar[j]:
                            w.put(2, c + s * t * R[:, 2], E(0, 1, 2), (), u, v, lambda X, o=s * R[:, 2]: o)
    w.dist = None
    return w


def torus(R0, r, f):
    w = bi.Wall(0, r)
    core = lambda X: X - R0 * np.array([X[0], X[1], 0]) / np.hypot(X[0], X[1])
    for a in bi.cuts(0, 2 * np.pi, 8 * f):
        for b in bi.cuts(-np.pi, np.pi, 4 * f):
            w.put(4, np.zeros(3), np.eye(3), (R0, r), a, b, core)
    return w


rows = []
for t in [float(v) for v in ts.split(",")]:
    t0 = time.time()
    if name.startswith("torus"):
        R0, r = (float(v) for v in name.split(":")[1:])
        c, walls = np.zeros(3), [torus(R0, r, fine)]
    else:
        s = scenes.scene(name + "-mid-b")
        c, R = scenes.pose(s, t)
        b = s["body"]
        W = rod(c, b["half"], R, fine) if b["kind"] == "box" else ring(c, b["half"], b["hole"], R, fine)
        L = np.array(s["room"]["hi"]) / 2
        walls = ([] if opened else [bi.box(-1, L, L, np.eye(3), 2 if fine == 1 else 3)]) + [W]
    B = bi.BI(walls, [(c, 1.0)], p)
    rows.append(dict(t=t, c=c.tolist(), R=B.R.tolist(), asym=B.asym, n=B.n, sec=time.time() - t0))
    print(name, t, np.round(np.diag(B.R), 5), "volume", B.vol, "n", B.n, "sec %.0f" % (time.time() - t0), flush=True)
    json.dump(dict(scene=name, p=p, fine=fine, open=opened, rows=rows), open(out, "w"))
