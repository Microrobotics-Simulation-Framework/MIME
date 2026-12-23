"""what both reference routes share: the cases, and the wanted boundary spacing. No solver here."""
import os, sys, json
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, ".."), os.path.join(H, "..", "..")]
import numpy as np, cases25 as C
try: import held25 as G; ALL = {**C.CASES, **G.CASES}
except ImportError: ALL = dict(C.CASES)
def curves(case):
    """[(piece number, -1 the walls; curve)]"""
    return [(-1, case["box"]["curves"][0])] + [(i, b) for i, p in enumerate(case["bodies"]) for b in p["curves"]]
def touch(b, x, n, ds=.03):
    """radius of the largest ball touching b at x on either side, from samples of b: half the local width, or the radius of curvature"""
    y = b.polygon(ds); d = y[None] - x[:, None]; q = (d ** 2).sum(-1); return np.where(q > 1e-16, q / np.maximum(2 * np.abs((d * n[:, None]).sum(-1)), 1e-14 + q * 1e-3), np.inf).min(1)
def features(case, b, t):
    """at parameters t of curve b: distance to every other curve; the touching ball; distance to b's own corners"""
    x, n = b.point(t), b.normal(t); d = np.min([o.distance(x) for _, o in curves(case) if o is not b] or [np.full(len(x), 1e9)], 0); w = touch(b, x, n) if not b.side else np.full(len(x), 1e9)
    c = b.point(np.array([k for k, _ in b.corners()])) if b.corners() else np.zeros((0, 2)); e = np.hypot(*(x[:, None] - c[None]).transpose(2, 0, 1)).min(1) if len(c) else np.full(len(x), 1e9); return x, d, w, e
def unit(case, i, U, Om, x): r = x - case["bodies"][i]["c"]; return np.stack([U[0] - Om * r[..., 1], U[1] + Om * r[..., 0]], -1)
def save(name, r): json.dump(r, open(os.path.join(H, "out", name + ".json"), "w"))
def load(name): return json.load(open(os.path.join(H, "out", name + ".json")))
def matrix(case, runs):
    """the resistance matrix in the case's axes (3 or 6 square), rows by motion"""
    ax = np.array(case["axes"]); nb = len(case["bodies"]); ms = list(case["motions"]); row = lambda r: np.concatenate([np.r_[ax @ np.array(r["F" + "1" * i]), r["T" + "1" * i]] for i in range(nb)]); A = np.array([row(runs[m]) for m in ms])
    want = [next(j for j, m in enumerate(ms) for k, (U, Om) in [list(case["motions"][m].items())[0]] if k == i and (np.allclose(U, ax[q]) and Om == 0 if q < 2 else Om == 1)) for i in range(nb) for q in range(3)]; return A[want]
def distance(cid, a, b):
    """largest difference of two results in the checker's norm; b sets the scale"""
    case = ALL[cid]; e = {}
    if any(case["motions"].values()): A, B = matrix(case, a), matrix(case, b); s = np.sqrt(np.abs(np.diag(B))); e["R"] = np.abs((A - B) / np.outer(s, s)).max()
    for m in b:
        if not case["motions"][m]: e["F"] = np.hypot(*np.subtract(a[m]["F"], b[m]["F"])) / np.hypot(*b[m]["F"])
        for q in b[m]:
            if q[0] == "Q" and q in a[m]: e[q] = abs(a[m][q] - b[m][q]) / abs(b[m]["Q_right"] if q == "Q_left" else b[m][q])
        if "ug" in b[m]: e["ug"] = max(e.get("ug", 0), np.hypot(*np.subtract(a[m]["ug"], b[m]["ug"]).T).max() / case["speed"][m])
    return {k: float(v) for k, v in e.items()}
