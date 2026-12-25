"""the answer at rounding offsets from each event of a random path (births, deaths, changes of wet bits), against the one-sided lines
through 1e-9, 2e-9 on either side (the nearer one): with and without the rule 'no piece without a wet face'.  args: seed body out"""
import sys, json, numpy as np
from bf import *
from audit import BOD, events, state
seed, bname, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
RC = [(f, True) for f in sys.argv[4].split(',')] if len(sys.argv) > 4 else (('none', True), ('A', True), ('A', False), ('BS', True), ('BS', False))
rg = np.random.default_rng(seed); me = Mesh(14, 14, [(4, 4, 8, 9), (10, 10, 14, 14)])
ang, off = BOD[bname]; body = (ang + rg.random() * 2 * np.pi, off * (0.9 + 0.2 * rg.random()))
c0 = np.array([7.4, 6.4]) + rg.random(2); th = rg.random() * 2 * np.pi; dr = np.array([np.cos(th), np.sin(th)]); U = np.array([0.8, 0.6])
ev = events(me, body, c0, dr, 1.0); Q = Quad(8); cache = {}; rec = []
def F(x, f, rc):
    S = Sys(Pose(me, [polybody(c0 + x * dr, *body)], 1.0, f, record=rc), Q, cache); return S.drag(U)[0], S.nk, S.nr
X = [0.0] + [sg * a for a in (1e-16, 3e-16, 1e-15, 3e-15, 1e-14, 1e-13, 1e-12) for sg in (1, -1)]
for k, (s, kd, ob) in enumerate(ev):
    if kd == 'tip' or min([abs(s - e[0]) for j, e in enumerate(ev) if j != k] + [1.0]) < 1e-5: continue
    (w0, b0), (w1, b1) = (state(Pose(me, [polybody(c0 + (s + d) * dr, *body)], 1.0)) for d in (-1e-6, 1e-6))
    r = dict(s=s, kind='birth' if (w1 & ~w0).any() else 'death' if (w0 & ~w1).any() else kd)
    for f, rc in RC:
        P = [F(s + x, f, rc)[0] for x in (1e-9, 2e-9, -1e-9, -2e-9)]; n = np.linalg.norm(P[0]); d = []; cnt = set()
        for x in X:
            q, nk, nr = F(s + x, f, rc); cnt.add((nk, nr))
            d.append(min(np.linalg.norm(q - P[0] - (x - 1e-9) / 1e-9 * (P[1] - P[0])), np.linalg.norm(q - P[2] - (x + 1e-9) / -1e-9 * (P[3] - P[2]))) / n)
        r[f + ('' if rc else '_norec')] = (float(np.max(d)), len(cnt))
    rec.append(r); print(r, flush=True); json.dump(rec, open(out, 'w'))
