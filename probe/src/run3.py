"""third driver.  python run3.py S|L BODY S0 S1
S: a body on lattice axes and its mirror image (x -> -x, exact in floating numbers): are the numbers mirror images?
L: a cap of height h over a lattice plane (generic pose): closure over the piece's own volume, sums of x n against (x - k) n."""
import sys, json, os, numpy as np, itertools, qc3 as qc, bodies
fam, name, s0, s1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
nodes, tris = bodies.make(name)
OFF = [(0, 0, 0), (.5, .5, .5), (0, .37, .61), (.5, 0, 0), (.5, .5, 0)]
recs = []
for s in range(s0, s1):
    rng = np.random.default_rng(90000 + s)
    rec = dict(fam=fam, body=name, seed=s)
    if fam == "S":
        p = list(itertools.permutations(range(3)))[s % 6]
        X = nodes[:, p] + np.array(OFF[s % 5], float)
        tr = tris if bodies.volume(X, tris) > 0 else tris[:, [0, 2, 1, 5, 4, 3]]
        trm = tr[:, [0, 2, 1, 5, 4, 3]]
        n = 9
        box = (np.full(3, -n), np.full(3, n))       # cells -n..n-1: k -> -1-k under the mirror
        for mode in ("reg", "regF", "regS"):
            W, AR, lo = qc.cut(X, tr, 16, mode, None, box)
            pp = qc.pieces(W, lo); r = dict(spread=pp["spread"], minV=float(pp["V"].min()), ncut=int((AR > 0).sum()))
            r["dV"] = r["dW"] = 0.0
            for ax in range(3):
                Xm = X.copy(); Xm[:, ax] *= -1
                Wm, ARm, _ = qc.cut(Xm, trm, 16, mode, None, box)
                pm = qc.pieces(Wm, lo)
                sg = np.ones(3); sg[ax] = -1
                r["dV"] = max(r["dV"], float(abs(np.flip(pm["V"], ax) - pp["V"]).max()))
                r["dW"] = max(r["dW"], float(abs(np.flip(Wm[..., 0, :], ax) * sg - W[..., 0, :]).max()))
            rec[mode] = r
    else:
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        Q *= np.sign(np.linalg.det(Q))
        Y = nodes @ Q.T
        # highest point of the replaced body along z, by Newton on the patch that holds it
        best = (-9, None)
        for t in tris:
            a, b, c, d, e, D = qc.monomials(Y[t]); z0 = Y[t[0]][2]
            H = np.array([[2 * c[2], d[2]], [d[2], 2 * e[2]]])
            if abs(np.linalg.det(H)) < 1e-14: continue
            u, v = np.linalg.solve(H, [-a[2], -b[2]])
            if u >= 0 and v >= 0 and u + v <= 1:
                best = max(best, (z0 + a[2] * u + b[2] * v + c[2] * u * u + d[2] * u * v + e[2] * v * v, None), key=lambda q: q[0])
        zt = max(best[0], Y[:, 2].max())
        rec["h"] = {}
        base = rng.random(3)
        for q in (2, 4, 6, 8, 10):
            h = 10.0 ** -q
            X = Y + np.array([base[0], base[1], 4 - zt + h])
            box = (np.floor(X.min(0)).astype(int) - 3, np.ceil(X.max(0)).astype(int) + 3)
            r = {}
            for loc in (False, True):
                W, AR, lo = qc.cut(X, tris, 16, "reg", None, box, local=loc)
                pp = qc.pieces(W, lo, loc)
                V3 = pp["V3"][..., 4 - lo[2]]
                cap = V3.max(0) > 0
                k = np.unravel_index(np.argmax(abs(V3).max(0)), V3.shape[1:])
                v = V3[(slice(None),) + k]
                r["local" if loc else "plain"] = dict(vol=float(v[2]), rel=float((v.max() - v.min()) / abs(v[2])) if v[2] else -1.0,
                    dry=float(abs(np.array([W[..., 0, 2][k + (4 - lo[2],)]]))[0]))
            rec["h"]["%g" % h] = r
    recs.append(rec)
os.makedirs("out", exist_ok=True)
json.dump(recs, open("out/%s_%s_%d.json" % (fam, name, s0), "w"))
if fam == "S":
    print("S", name, "poses", len(recs), "cut", sum(r["reg"]["ncut"] for r in recs), " ".join("| %s spread %.1e dV %.1e dW %.1e over 0.1 in %d" % (m, max(r[m]["spread"] for r in recs), max(r[m]["dV"] for r in recs), max(r[m]["dW"] for r in recs), sum(r[m]["dW"] > .1 for r in recs)) for m in ("reg", "regF", "regS")))
else:
    for h in recs[0]["h"]:
        print("L", name, h, "vol/h^2 %.2f..%.2f" % (min(r["h"][h]["local"]["vol"] for r in recs) / float(h) ** 2, max(r["h"][h]["local"]["vol"] for r in recs) / float(h) ** 2),
              "closure over the piece: plain %.1e local %.1e" % tuple(max(r["h"][h][m]["rel"] for r in recs) for m in ("plain", "local")))
