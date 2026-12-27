"""Cell matrices of the lean list for one pose: ids, viscous + inertia part per cell; loads: six motions, old flow."""
import numpy as np, scipy.sparse as sp, time
import lean, scenes
from lean import TRI


def body(s, t):
    c, R = scenes.pose(s, t)
    return lean.Box(c, s["body"]["half"], R) if s["body"]["kind"] == "box" else lean.Ball(c, s["body"]["rad"])


def problem(name, h, al, fields="ap", nlay=None, off=(0, 0, 0), dt=0.025, n=6, ntet=2, nang=48, small=None, t=None, oldflow=True):
    s = scenes.scene(name + "-mid-b")
    if small:                                   # smaller room: widths; body in the middle, a little off
        s["room"] = dict(kind="box", lo=(0., 0., 0.), hi=tuple(small))
        s["path"] = dict(s["path"], c0=tuple(np.array(small) / 2 + np.array([-.1, .07, -.1])))
    r = s["room"]
    room = lean.Room(r["lo"], r["hi"]) if r["kind"] == "box" else lean.RoundRoom(r["cen"], r["rad"])
    L = lean.lengths(1.0, al, h, least=1 / 16)
    if nlay is not None:
        L = L[:nlay]
    t = dt if t is None else t
    m = lean.March(room, body(s, t - dt), h, mu=1.0, rho=0.0, fields=fields, ntet=ntet, n=n, off=off, layers=L, nang=nang)
    if al and oldflow:
        m.step(body(s, t - dt), None, V=np.concatenate(scenes.rate(s, t - dt)))
    old, xo = m.space, m.x
    new = lean.Space(room, body(s, t), **m.arg)
    m.cache = {}
    t0 = time.time()
    acc = {}
    rhs = np.zeros(new.n)
    nf = new.nf
    npt = 0
    for c, X, w, inb, far in m.points(new, old if al and oldflow else None):
        f = ~inb
        if not f.any():
            continue
        npt += f.sum()
        uo = old.velocity(c, X[f], xo) if al and oldflow else None
        ids, K, M, q = lean.local(new, c, X[f], w[f], uo)
        if q is not None:
            rhs[ids] += al * q
        A = K + al * M
        acc.setdefault(c, []).append((ids, A))
    cells, E = [], []
    KR = np.zeros((nf, 6))
    S0 = np.zeros((6, 6))
    for c, L_ in acc.items():
        ids = L_[0][0]
        for q in L_[1:]:
            ids = np.union1d(ids, q[0])
        A = np.zeros((len(ids),) * 2)
        o = np.argsort(L_[0][0])
        for i, a in L_:
            k = np.searchsorted(np.sort(ids), i)
            A[np.ix_(k, k)] += a
        ids = np.sort(ids)
        g = ids < nf
        KR[ids[g]] += A[np.ix_(g, ~g)] @ np.eye(6)[ids[~g] - nf] if (~g).any() else 0
        if (~g).any():
            S0[np.ix_(ids[~g] - nf, ids[~g] - nf)] += A[np.ix_(~g, ~g)]
        cells.append(c)
        E.append((ids[g], A[np.ix_(g, g)]))
    # field number, component, lattice place of every function
    fld = np.empty(nf, int); place = np.empty((nf, 3), int); com = np.zeros(nf, int)
    G = np.stack(np.unravel_index(np.arange(new.m), new.g), 1)
    for j, f in enumerate(new.fields):
        for k in range(1 if f == "p" else 3):
            a = new.start[f] + k * new.m
            fld[a:a + new.m] = j; com[a:a + new.m] = k; place[a:a + new.m] = G
    B = np.concatenate([-KR, rhs[:nf, None]], 1) if al and oldflow else -KR
    return dict(cells=np.array(cells), E=E, B=B, S0=S0, nf=nf, fld=fld, com=com, place=place, g=new.g, fields=new.fields, layers=L, points=npt, t_asm=time.time() - t0, h=h)
