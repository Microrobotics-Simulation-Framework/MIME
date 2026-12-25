"""drivers.  python run.py FAMILY BODY S0 S1   ->  out/FAMILY_BODY_S0.json
R: random poses.  A: body axes on lattice axes, whole and half offsets, shifted by tiny steps."""
import sys, json, os, itertools, numpy as np, qc, bodies

fam, name, s0, s1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
nodes, tris = bodies.make(name)
OFF = [(0, 0, 0), (.5, .5, .5), (0, .37, .61), (.5, 0, 0), (.5, .5, 0)]
ROT = []
for p in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        M = np.zeros((3, 3))
        for i in range(3):
            M[i, p[i]] = sg[i]
        if np.linalg.det(M) > 0:
            ROT.append(M)
DEL = [0.0, -2.0 ** -50, 2.0 ** -50, -1e-13, 1e-13, -1e-9, 1e-9, -1e-6, 1e-6]


def summ(W, AR, lo, X):
    p = qc.pieces(W, lo)
    V = p["V"]
    cutc = AR > 0
    return p, dict(ncut=int(cutc.sum()), spread=p["spread"], col=p["col"], sumerr=float(V.sum() - bodies.volume(X, tris)),
                   minV=float(V.min()), maxV1=float(V.max() - 1), nneg=int((V < -1e-13).sum() + (V > 1 + 1e-13).sum()),
                   minAR=float(AR.min()))


def sampled(name, Q, t, lo, shape, m=20):
    """cell volumes of the TRUE body by m^3 mid points a cell: an independent, coarse check."""
    g = (np.arange(m) + 0.5) / m
    out = np.zeros(shape)
    ys = (lo[1] + np.arange(shape[1])[:, None] + g).ravel()
    zs = (lo[2] + np.arange(shape[2])[:, None] + g).ravel()
    for ix in range(shape[0]):
        Xg = np.stack(np.meshgrid(lo[0] + ix + g, ys, zs, indexing="ij"), -1)
        ins = bodies.inside(name, (Xg - t) @ Q)
        out[ix] = ins.reshape(m, shape[1], m, shape[2], m).mean(axis=(0, 2, 4))
    return out


def ties(X):
    P = X[tris]
    nt = 0; nflat = 0
    for co in range(3):
        c = P[:, :, co]
        for (i, j, m) in ((0, 1, 3), (1, 2, 4), (2, 0, 5)):
            nt += int(((c[:, i] == c[:, j]) & (c[:, i] == c[:, m]) & (c[:, i] == np.round(c[:, i]))).sum())
        nflat += int(((c == c[:, :1]).all(1) & (c[:, 0] == np.round(c[:, 0]))).sum())
    return nt, nflat


recs = []
for s in range(s0, s1):
    rec = dict(fam=fam, body=name, seed=s, ntri=len(tris))
    if fam == "O":
        # the same pose cut on three refinements of the ball: each cell against the finest
        rng = np.random.default_rng(5000 + s)
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        t = rng.random(3)
        box = (np.array([-7, -7, -7]), np.array([8, 8, 8]))
        Vl = []
        for nm in ("ball320p", "ball1280p", "ball5120p"):
            nd, tr = bodies.make(nm)
            Xn = nd @ Q.T + t
            W, AR, lo = qc.cut(Xn, tr, 16, "reg", None, box)
            pp = qc.pieces(W, lo)
            Vl.append(pp["V"])
            rec[nm] = dict(spread=pp["spread"], whole=float((bodies.volume(Xn, tr) - 4 / 3 * np.pi * 2.5 ** 3) / (4 / 3 * np.pi * 2.5 ** 3)), ncut=int((AR > 0).sum()))
        rec["e320"] = float(abs(Vl[0] - Vl[2]).max()); rec["e1280"] = float(abs(Vl[1] - Vl[2]).max())
    elif fam == "C":
        # a generic pose with one node put exactly on a lattice point (kind 0) or on one lattice plane (kind 1)
        rng = np.random.default_rng(9000 + s)
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        j = int(rng.integers(len(nodes)))
        X = nodes @ Q.T
        X = X + (np.round(X[j]) - X[j]) + (rng.random(3) * [0, 1, 1] if s % 2 else 0)
        X[j, 0] = np.round(X[j, 0])
        if s % 2 == 0:
            X[j] = np.round(X[j])
        box = (np.floor(X.min(0)).astype(int) - 3, np.ceil(X.max(0)).astype(int) + 3)
        W, AR, lo = qc.cut(X, tris, 16, "reg", None, box)
        p, rec["reg"] = summ(W, AR, lo, X)
        rec["kind"] = s % 2
        for mode in ("regF", "curveD", "curveF", "curveC"):
            Wm, ARm, _ = qc.cut(X, tris, 16, mode, None, box)
            pm, rec[mode] = summ(Wm, ARm, lo, X)
            rec[mode]["dV"] = float(abs(pm["V"] - p["V"]).max()); rec[mode]["dW"] = float(abs(Wm - W).max())
    elif fam == "F":
        # aligned, shift 0: the mirrored half-open rule against the rule
        Q = ROT[(7 * s) % 24]
        t0 = np.array(OFF[s % 5], float)
        X = nodes @ Q.T + t0
        box = (np.floor(X.min(0)).astype(int) - 4, np.ceil(X.max(0)).astype(int) + 4)
        rec["ties"], rec["flat"] = ties(X)
        W, AR, lo = qc.cut(X, tris, 16, "reg", None, box)
        p, rec["reg"] = summ(W, AR, lo, X)
        Wm, ARm, _ = qc.cut(X, tris, 16, "regF", None, box)
        pm, rec["regF"] = summ(Wm, ARm, lo, X)
        rec["regF"]["dV"] = float(abs(pm["V"] - p["V"]).max()); rec["regF"]["dW"] = float(abs(Wm - W).max())
        # the rule's numbers against the pose 1e-9 below (the side the symbolic shift names) and above
        for nm, dl, md in (("minus", -1e-9, "reg"), ("plus", 1e-9, "regF")):
            Wd, ARd, _ = qc.cut(nodes @ Q.T + (t0 + dl), tris, 16, "reg", None, box)
            Wref = W if md == "reg" else Wm
            rec[nm] = float(abs(Wd - Wref).max())
    elif fam == "R":
        rng = np.random.default_rng(1000 + s)
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        t = rng.random(3)
        X = nodes @ Q.T + t
        box = (np.floor(X.min(0)).astype(int) - 3, np.ceil(X.max(0)).astype(int) + 3)
        st = {}
        W, AR, lo = qc.cut(X, tris, 16, "reg", st, box)
        p, rec["reg"] = summ(W, AR, lo, X)
        rec["points"] = st["points"]; rec["subints"] = st["subints"]
        W2, AR2, _ = qc.cut(X, tris, 24, "reg", None, box)
        p2, _x = summ(W2, AR2, lo, X)
        rec["n24_dV"] = float(abs(p2["V"] - p["V"]).max()); rec["n24_dW"] = float(abs(W2 - W).max())
        for mode in ("curveD", "curveF"):
            Wm, ARm, _ = qc.cut(X, tris, 16, mode, None, box)
            pm, rec[mode] = summ(Wm, ARm, lo, X)
            rec[mode]["dV"] = float(abs(pm["V"] - p["V"]).max()); rec[mode]["dW"] = float(abs(Wm - W).max())
        # sizes of the pieces and the closure relative to them
        V = p["V"]; sp = p["V3"].max(0) - p["V3"].min(0)
        small = (AR > 0) & (V > 0) & (V < 1e-4)
        rec["nsmall"] = int(small.sum()); rec["relsmall"] = float((sp[small] / V[small]).max()) if small.any() else 0.0
        if bodies.inside(name, nodes[:1]) is not None and s % 4 == 0:
            Vs = sampled(name, Q, t, lo, V.shape)
            rec["samp_reg"] = float(abs(Vs - V).max())
    else:
        Q = ROT[(7 * s) % 24]
        t0 = np.array(OFF[s % 5], float)
        X0 = nodes @ Q.T + t0
        box = (np.floor(X0.min(0)).astype(int) - 4, np.ceil(X0.max(0)).astype(int) + 4)
        rec["ties"], rec["flat"] = ties(X0)
        base = None
        rec["shift"] = {}
        for dl in DEL:
            X = nodes @ Q.T + (t0 + dl)
            r = {}
            W, AR, lo = qc.cut(X, tris, 16, "reg", None, box)
            p, r["reg"] = summ(W, AR, lo, X)
            if base is None:
                base = (W, p)
                rec["ncut"] = r["reg"]["ncut"]
                Vs = sampled(name, Q, t0, lo, p["V"].shape) if bodies.inside(name, nodes[:1]) is not None else None
            r["dV0"] = float(abs(p["V"] - base[1]["V"]).max())
            r["dW0"] = float(abs(W - base[0]).max())
            r["ddry0"] = float(abs(p["dry"] - base[1]["dry"]).max())
            modes = ("curveD", "curveF", "curveC") if abs(dl) < 1e-14 else ("curveD",)
            for mode in modes:
                Wm, ARm, _ = qc.cut(X, tris, 16, mode, None, box)
                pm, r[mode] = summ(Wm, ARm, lo, X)
                r[mode]["dV"] = float(abs(pm["V"] - p["V"]).max()); r[mode]["dW"] = float(abs(Wm - W).max())
                if Vs is not None and dl == 0.0:
                    r[mode]["samp"] = float(abs(Vs - pm["V"]).max())
            if Vs is not None and dl == 0.0:
                r["reg"]["samp"] = float(abs(Vs - p["V"]).max())
            rec["shift"]["%g" % dl] = r
    recs.append(rec)
os.makedirs("out", exist_ok=True)
json.dump(recs, open("out/%s_%s_%d.json" % (fam, name, s0), "w"))
print(json.dumps(recs)[:3000])
