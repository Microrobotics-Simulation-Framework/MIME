"""100 random scenes, no solves: does a check of the tree mark every body the levels did not see?
A disc of radius 1 and 6 to 12 thin discs (radius 0.004 to 0.2) in the round container; the tree is made (g) by the rule with every body,
(b) by the rule WITHOUT some thin discs, (c) by the rule with the depth cut at 3 to 6 levels.  Truth by this file's own dense sampling and own search of the leaves.
python scenes.py OUT.jsonl I N"""
import sys, json, numpy as np, model as M, space as SP, cases25 as C, rules as RU, pl as PL


def scene(seed):
    rng = np.random.default_rng(1000 + seed); n = int(rng.integers(6, 13)); S = [(float(rng.uniform(-.5, .5)), 0., 1.)]
    while len(S) < n + 1:
        r = float(np.exp(rng.uniform(np.log(.004), np.log(.2))))
        for m in range(10000):
            if len(S) % 3 == 0: a, b, q = S[int(rng.integers(len(S)))]; t = rng.uniform(0, 2 * np.pi); d = r + q + .01; c = (a + d * np.cos(t), b + d * np.sin(t))
            else: c = (rng.uniform(-3, 3), rng.uniform(-3, 3))
            if np.hypot(*c) + r < 3.7 and all(np.hypot(c[0] - a, c[1] - b) - r - q >= .01 - 1e-12 for a, b, q in S): break
        else: continue
        S.append((float(c[0]), float(c[1]), r))
    kind = 'gbc'[seed % 3]; q = float(rng.choice([1., 2., 4.])); hide = [bool(rng.random() < .5) for _ in S[1:]] if kind == 'b' else [False] * n
    if kind == 'b' and not any(hide): hide[0] = True
    return S, kind, q, hide, int(rng.integers(3, 7)), tuple(rng.uniform(0, 1, 2)) + (float(rng.uniform(0, np.pi / 2)),)


def own_locate(L, h, X):
    """leaf edge at each point, by a search of the leaf list (nothing shared with the tree's own search)"""
    D = {tuple(q) for q in L.tolist()}; K = int(L[:, 0].max()); o = np.zeros(len(X))
    for n, (x, y) in enumerate(X):
        for k in range(K, -1, -1):
            H = h / 2. ** k
            if (k, int(np.floor(x / H)), int(np.floor(y / H))) in D: o[n] = H; break
    return o


def run(seed):
    S, kind, q, hide, kcap, pose = scene(seed); num = dict(rho=6.4 / q, gamma=2. / q, kappa=8. / q, beta=1.)
    B = [C.rigid(C.disc(S[0][:2], 1.))]; vis = [C.disc((a, b), r) for (a, b, r), hd in zip(S[1:], hide) if not hd]; hid = [C.disc((a, b), r) for (a, b, r), hd in zip(S[1:], hide) if hd]
    mk = lambda cur: dict(letter='S', eq='stokes', motions={}, axes=((1, 0), (0, 1)), report='F', box=PL.ring(4.), bodies=B + ([dict(kind='fixed', curves=cur)] if cur else []), mode='each', pl=dict(num, K_max=kcap if kind == 'c' else 14))
    s = PL.Scene(mk(vis), pose, {**M.OPT, 'K_max': 14}); Cc = s.cells(); tr = SP.Tree(Cc, 1.); L = RU.leaves(Cc)
    order = [k for k, hd in enumerate(hide) if not hd] + [k for k, hd in enumerate(hide) if hd]            # the full scene lists the seen discs first, then the hidden
    sf = PL.Scene(dict(mk(vis + hid), pl=dict(num, K_max=14)), pose, {**M.OPT, 'K_max': 14}); w = sf.want(); ms, lf = RU.mark(tr, w, 1.); n2, mx, two = RU.owners_in_leaf(lf, w.own); nl, worst = RU.mark_leaves(Cc, w, 1.)
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False); bodies = []
    for p, k in enumerate(order):
        a, b, r = S[1 + k]; X = sf.f.X(np.stack([a + r * np.cos(t), b + r * np.sin(t)], 1)); H = own_locate(L, 1., X); m = w.own == p + 2
        # truth: the largest leaf on its surface against the cell its own radius asks, the rule's snap allowed for (a leaf at most twice too fine is not asked)
        ask = 2. ** -np.ceil(np.log2(1. / min(r / num['rho'], 1.)) - 1e-6)
        bodies.append(dict(r=r, hidden=hide[k], hmax=float(H.max()), ask=float(ask), unseen=bool(H.max() > ask * 1.000001), larger=bool(H.max() >= 2 * r), miss=int(ms[m].max()), two=bool(set(lf[m].tolist()) & two)))
    return dict(seed=seed, kind=kind, q=q, kcap=kcap if kind == 'c' else None, n=len(S) - 1, leaves=len(L), levels=len(Cc) - 1, capped=s.stop['cells'], mark_leaves=nl, mark_worst=worst, two=[n2, mx], big_miss=int(ms[w.own == 1].max()), wall_miss=int(ms[w.own == 0].max()), bodies=bodies)


if __name__ == '__main__':
    for seed in range(100)[int(sys.argv[2])::int(sys.argv[3])]:
        try: r = run(seed)
        except Exception as e:
            import traceback; r = dict(seed=seed, error=repr(e)[:300], tb=traceback.format_exc(limit=-3)[-500:])
        open(sys.argv[1], 'a').write(json.dumps(r) + '\n'); print({k: v for k, v in r.items() if k != 'bodies'}, flush=True)
