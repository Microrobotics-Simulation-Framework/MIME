"""second driver.  python run2.py FAMILY BODY S0 S1 -> out/FAMILY_BODY_S0.json
G: generic poses, fresh seeds.  T: a wall point tangent to a lattice plane / line, on a lattice point, over tiny offsets.
E: body axes on lattice axes over tiny offsets; box and barrel against their exact volumes."""
import sys, json, os, itertools, numpy as np, qc2 as qc, bodies

fam, name, s0, s1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
nodes, tris = bodies.make(name)
turned = tris[:, [1, 2, 0, 4, 5, 3]]
OFF = [(0, 0, 0), (.5, .5, .5), (0, .37, .61), (.5, 0, 0), (.5, .5, 0)]
ROT = []
for p in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        M = np.zeros((3, 3))
        for i in range(3):
            M[i, p[i]] = sg[i]
        if np.linalg.det(M) > 0:
            ROT.append(M)
DEL = [0.0, -1e-15, 1e-15, -1e-12, 1e-12, -1e-9, 1e-9, -1e-6, 1e-6]


def summ(W, AR, lo, X):
    p = qc.pieces(W, lo)
    M, ms = qc.moments(W, lo)
    V = p["V"]
    return V, M, p["dry"], dict(ncut=int((AR > 0).sum()), spread=p["spread"], mspread=ms, sumerr=abs(float(V.sum() - bodies.volume(X, tris))),
                      minV=float(V.min()), maxV1=float(V.max() - 1), nneg=int((V < -1e-13).sum() + (V > 1 + 1e-13).sum()))


def exact(name, Q, t, lo, shape):
    """volumes of box and barrel in cells mapped back into the body frame (Q a signed permutation)."""
    out = np.zeros(shape)
    gx, gw = np.polynomial.legendre.leggauss(4)
    for i in np.ndindex(*shape):
        c0 = (np.array(i) + lo - t) @ Q
        c1 = (np.array(i) + lo + 1 - t) @ Q
        a, b = np.minimum(c0, c1), np.maximum(c0, c1)
        if name == "box":
            h = np.array([1.5, 1.0, 0.5])
            out[i] = np.prod(np.maximum(np.minimum(b, h) - np.maximum(a, -h), 0))
            continue
        y0, y1 = max(a[1], -1.5), min(b[1], 1.5)
        dz = min(b[2], 1.5) - max(a[2], -1.5)
        if dz <= 0 or y1 <= y0:
            continue
        br = [y0, y1]
        for x in (a[0], b[0], -a[0], -b[0]):
            q = 2 * (1.5 - x)
            if q > 0:
                br += [z for z in (np.sqrt(q), -np.sqrt(q)) if y0 < z < y1]
        br = sorted(br)
        A = 0.0
        for p, q in zip(br[:-1], br[1:]):
            y = (p + q) / 2 + (q - p) / 2 * gx
            w = 1.5 - y * y / 2
            A += (q - p) / 2 * (gw * np.maximum(np.minimum(b[0], w) - np.maximum(a[0], -w), 0)).sum()
        out[i] = A * dz
    return out


def compare(X, box, rec, base=None, ctl=False):
    st = {}
    W, AR, lo = qc.cut(X, tris, 16, "reg", st, box)
    V, M, dry, rec["reg"] = summ(W, AR, lo, X)
    rec["pts"] = st["points"]
    for nm, tr, mode in (("turn", turned, "reg"), ("arc", tris, "arc")) + ((("curveC", tris, "curveC"), ("curveD", tris, "curveD")) if ctl else ()):
        W2, AR2, _ = qc.cut(X, tr, 16, mode, None, box)
        V2, M2, dry2, r = summ(W2, AR2, lo, X)
        r["dV"] = float(abs(V2 - V).max()); r["dM"] = float(abs(M2 - M).max()); r["dW"] = float(abs(W2 - W)[..., 0, :].max())
        rec[nm] = r
    if base is not None:
        rec["dV0"] = float(abs(V - base[0]).max()); rec["dM0"] = float(abs(M - base[1]).max()); rec["dW0"] = float(abs(W - base[2])[..., 0, :].max())
    return V, M, W, lo


def rnd(rng):
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def bx(X):
    return (np.floor(X.min(0)).astype(int) - 4, np.ceil(X.max(0)).astype(int) + 4)


recs = []
for s in range(s0, s1):
    rec = dict(fam=fam, body=name, seed=s, ntri=len(tris))
    rng = np.random.default_rng(70000 + s)
    if fam == "G":
        X = nodes @ rnd(rng).T + rng.random(3)
        box = bx(X)
        compare(X, box, rec)
        qc.STABLE = False
        W, AR, lo = qc.cut(X, tris, 16, "reg", None, box)
        rec["old"] = summ(W, AR, lo, X)[3]
        qc.STABLE = True
        for n in (6, 8, 12):
            W, AR, lo = qc.cut(X, tris, n, "reg", None, box)
            rec["n%d" % n] = summ(W, AR, lo, X)[3]
    elif fam == "T":
        kind = s % 4
        t = tris[rng.integers(len(tris))]
        P6 = nodes[t]
        a, b, c, d, e, D = qc.monomials(P6)
        u, v = rng.random(2) * 0.8 + 0.1
        if u + v > 0.95:
            u, v = 1 - u, 1 - v
        if kind == 3:
            u, v = 0.0, 0.0
        r0 = P6[0] + a * u + b * v + c * u * u + d * u * v + e * v * v
        N = np.cross(a + 2 * c * u + d * v, b + d * u + 2 * e * v)
        N = N / np.linalg.norm(N)
        A = rng.normal(size=3); A -= (A @ N) * N; A /= np.linalg.norm(A)
        F = np.stack([A, np.cross(N, A), N])          # rows: the body's frame at the point
        if kind == 1:
            th = 2 * np.pi * rng.random()             # normal across the z line, tangent plane holds the line
            Q = np.stack([np.cos(th) * N - np.sin(th) * F[1], np.sin(th) * N + np.cos(th) * F[1], A])
        else:
            Q = np.roll(F, int(rng.integers(3)), 0)
        if np.linalg.det(Q) < 0:
            Q[2] *= -1
        tgt = {0: [0.37, 0.61, 0.23], 1: [0, 0, 0.29], 2: [0, 0, 0], 3: [0, 0, 0]}[kind]
        tgt = np.array(tgt, float)
        nn = Q @ N
        if kind == 0:
            tgt[np.argmax(abs(nn))] = 0.0
        X0 = (nodes - r0) @ Q.T + tgt
        box = bx(X0)
        rec["kind"] = kind; rec["shift"] = {}
        base = None
        for dl in DEL:
            r = {}
            q = compare(X0 + dl * nn, box, r, base)
            base = base or q
            rec["shift"]["%g" % dl] = r
    else:
        Q = ROT[(7 * s) % 24]; t0 = np.array(OFF[s % 5], float)
        box = bx(nodes @ Q.T + t0)
        rec["shift"] = {}; base = None
        for dl in DEL:
            r = {}
            q = compare(nodes @ Q.T + (t0 + dl), box, r, base, ctl=True)
            if name in ("box", "barrel"):
                ex = exact(name, Q, t0 + dl, q[3], q[0].shape)
                r["ex"] = float(abs(ex - q[0]).max()); r["exsum"] = float(ex.sum())
            base = base or q
            rec["shift"]["%g" % dl] = r
        rec["rand"] = {}
        X = nodes @ Q.T + t0
        for rt in (1e-12, 1e-6, 1e-3):
            qc.RT = rt
            W2, AR2, lo = qc.cut(X, tris, 16, "rand", None, box)
            V2, M2, dry2, r = summ(W2, AR2, lo, X)
            r["dV"] = float(abs(V2 - base[0]).max()); r["dM"] = float(abs(M2 - base[1]).max()); r["dW"] = float(abs(W2 - base[2])[..., 0, :].max())
            rec["rand"]["%g" % rt] = r
    recs.append(rec)
os.makedirs("out", exist_ok=True)
json.dump(recs, open("out/%s_%s_%d.json" % (fam, name, s0), "w"))
print(json.dumps(recs)[:1500])
