"""rooms.py OUT CASE...: closed rooms joined by one narrow square channel; rows by face, one leaf system; the loop against two direct solves in which every cut's balance is a row of its own at unit size.
CASE = P:WIDTH:PLACE:I (a channel through a slab across x = PLACE, big box; y, z, length drawn from I; region kind after a comma: P:1e-3:0,h:4) or Q:WIDTH (one fixed channel, axes turned; WIDTH 0: its own 1.5e-4).
loads: body (white in energy), lift (a field's own flows and moments), unit (unit flow through the channel), press (the force that would push flow through the channel and must do nothing, plus body at equal energy)."""
import itertools, json, os, resource, sys, time, traceback, types
os.environ.setdefault('CUT', '1e-12')
import numpy as np, scipy.sparse as sp
import scipy.sparse.csgraph as cg
import boxrig, own3, two, jl
from boxrig import BoxRig, region
from levels import leaf_level, KCUT
from wdisc import WDisc
from wslots import Slots
from facemap import FaceMap
LD = np.longdouble
nr = lambda x: np.sqrt((x**2).sum(0)).astype(float)
LO, HI = np.array([-5.6, -5.4, -5.7]), np.array([5.7, 5.6, 5.3])
F9 = 99.


def slab(a, b, y, z, l):
    return [((a, -F9, -F9), (b, y, F9)), ((a, y + l, -F9), (b, F9, F9)), ((a, y, -F9), (b, y + l, z)), ((a, y, z + l), (b, y + l, F9))]


def scene(name):
    """-> rig, axis of the channel, slab ends"""
    q = name.split(':')
    if q[0] == 'Q':                                                   # drawn as in the other seat's scene
        r = np.random.default_rng([904417, sum(map(ord, 'throat')), 6])
        u = r.uniform
        l = 10**(np.log10(.3) + (np.log10(1e-6) - np.log10(.3)) * (6 + u()) / 10)
        l = float(q[1]) or l
        x = float(r.choice((-2, 2)))
        x += u(-.3, .3)
        T = u(.4, 1.2)
        y, z = u(-3, 3, 2)
        B = slab(x - T, x + T, y, z, l)
        pm = r.permutation(3)
        B = [(tuple(np.array(a)[pm]), tuple(np.array(b)[pm])) for a, b in B]
        return BoxRig(B, 0, None, 1.0, LO, HI), int(np.flatnonzero(pm == 0)[0]), (x - T, x + T), l
    p = (q[2] + ',u').split(',')
    r = np.random.default_rng([52903, 5, int(q[3])])
    u = r.uniform
    l, x = float(q[1]), float(p[0])
    ab = x - u(.25, .9), x + u(.25, .9)
    y, z = u(-1.7, 1.7, 2)
    L, R = region(p[1])
    return BoxRig(slab(*ab, y, z, l), L, R, 1.0, LO, HI), 0, ab, l


def tree(ends, wt, nl):
    """each part of a spanning tree of the widest parts cuts the leaves in two: the far side's leaves"""
    m = sp.coo_matrix((-wt, (ends[:, 0], ends[:, 1])), (nl, nl)).tocsr()
    m = cg.minimum_spanning_tree(m)
    m = (m + m.T).tocsr()
    seen, r, c, k = np.zeros(nl, bool), [], [], 0
    for a in range(nl):
        if seen[a]:
            continue
        o, pr = cg.breadth_first_order(m, a, directed=False)
        seen[o] = True
        sub = {i: [i] for i in o.tolist()}
        for i in o[:0:-1].tolist():
            r += [k] * len(sub[i])
            c += sub[i]
            k += 1
            sub[pr[i]] += sub.pop(i)
    return sp.csr_matrix((np.ones(len(r)), (r, c)), (k, nl))


def one(name, out):
    t0 = time.time()
    rig, ax, ab, l = scene(name)
    Y = WDisc(rig, 'wet')
    Y.assemble()
    nl, n = Y.nl, Y.n
    P = FaceMap(Y)
    A = Y.sparse_root()
    mid = np.array([v.x0[ax] + v.h * v.md[ax] for v in Y.leaves])
    vol = np.array([v.vol for v in Y.leaves])
    box = [(v.a[ax], v.a[ax] + v.l[ax]) for v in Y.leaves]
    room = np.array([a >= ab[1] - 1e-9 for a, _ in box])              # leaves wholly beyond the slab
    far = np.array([b > ab[1] + 1e-9 for _, b in box])                # and those that reach beyond it
    kap = Y.F.multiply(Y.F).multiply(1 / Y.kd).sum(1)
    cap = np.sqrt(np.asarray(kap).ravel())
    side = np.where(far, 1., 0.)
    cut = Y.Inc.T @ side                                              # +-1 at the parts that lead into the closed room
    parts = np.flatnonzero(cut)
    rec = dict(case=name, width=l, axis=ax, slab=ab, n=n, leaves=nl, parts=len(Y.pi), sets=int(P.fo.ns), into_room=len(parts), leaves_inside=int(sum(a > ab[0] and b < ab[1] and v < .5 * l for (a, b), v in zip(box, vol))), cut=KCUT, least=float(vol.min()))
    off = np.cumsum([0] + [len(d) for d in Y.D])
    inc = Y.Inc.tocsc()
    inc.sort_indices()
    e, g = inc.indices.reshape(-1, 2), inc.data.reshape(-1, 2)
    e = np.where(g[:, :1] > 0, e, e[:, ::-1])
    leaf = np.repeat(np.arange(nl), np.diff(off))
    sy = types.SimpleNamespace(n=n, m=Y.F.shape[0], nl=nl, F=Y.F.tocsr(), ends=e, Bm=Y.Bm.tocsr(), di=1 / Y.kd, leaf=leaf)
    r = np.random.default_rng(1)
    f, y, m = np.zeros((n, 4)), np.zeros((len(Y.pi), 4)), np.zeros((3 * nl, 4))
    for c, D in zip(Y.cols, Y.D):
        f[c, 0] += D.T @ r.standard_normal(81)[:len(D)]
    u = r.standard_normal(n) / np.sqrt(Y.kd)
    y[:, 1], m[:, 1] = Y.F @ u, Y.Bm @ u
    i, j = int(np.argmax(np.where(~far, vol, 0) * (mid < ab[0]))), int(np.argmax(np.where(room, vol, 0)))
    for p, w in P.fo.way(i, j):
        y[p, 2] += w
    C0 = sp.vstack([Y.F, Y.Bm]).tocsr()
    M = tree(e, cap, nl)
    R = sp.block_diag([M @ Y.Inc, sp.identity(3 * nl)]).tocsr()
    sc = 1 / np.sqrt(np.asarray((R @ C0).multiply(R @ C0).multiply(1 / Y.kd).sum(1)).ravel())

    def direct(k):
        _, u1, _, h1 = own3.solve(sy, A.copy(), f[:, k], y[:, k], m[:, k], np.zeros((len(k), len(k))))
        u2, p2, h2 = two.settled(A, C0, R, f[:, k], np.vstack([y, m])[:, k], leaf)
        return u1, h1, u2, p2, h2
    u1, h1, u2, p2, h2 = direct([0, 1, 2])
    lk = A.T @ (A @ u2[:, 2].astype(float))                          # the force whose answer is "no flow"
    un = float(nr(A @ u2[:, 2:3].astype(float))[0])
    s0 = float(nr(A @ u2[:, :1].astype(float))[0])
    f[:, 3] = f[:, 0] + lk * s0 / un
    v1, g1, v2, q2, g2 = direct([3])
    u1, u2, p2 = np.hstack([u1, v1]), np.hstack([u2, v2]), np.hstack([p2, q2])
    d = np.vstack([y, m])
    V2 = two.mul(A, u2)
    size = nr(V2)
    apart = nr(two.mul(A, u1) - V2) / size
    lr = lambda x: float('%.3g' % x)
    rec['direct'] = dict(first=[h1['last'], g1['last']], first_rows=[h1['rows'], g1['rows']], second=h2['last'] + g2['last'], second_rows=h2['rows'] + g2['rows'], plain_failed='plain' in h2 or 'plain' in g2, apart=apart.tolist())
    # the flow into the closed room of any answer, from the stored flux of each part: over the flux row's own size (energy norm), and over the flow asked
    q = Y.F.tocsr()
    row = np.zeros((1, n))
    row = (sp.csr_matrix(cut[None]) @ q)
    own = float(np.sqrt((row.multiply(row) @ (1 / Y.kd))[0]))
    flow = lambda x, k: float((two.mul(row, x.astype(LD)) - LD(1) * (cut @ y[:, k])).ravel()[0])
    # control: the balance of the cut through the channel left out of the rows, all else as before: how far the answer moves, i.e. what a leak is worth
    R1 = (M @ Y.Inc).tocsr()
    hit = [i for i in range(R1.shape[0]) if set(R1.indices[R1.indptr[i]:R1.indptr[i + 1]].tolist()) == set(parts.tolist())]
    rec['room_row'] = len(hit)
    keep = np.setdiff1d(np.arange(R.shape[0]), hit)
    x, _, h = two.settled(A, C0, R[keep], f, d, leaf)
    rec['leak_control'] = dict(moved=(nr(two.mul(A, x) - V2) / size).tolist(), last=h['last'], flow=[flow(x[:, [k]], k) / own / size[k] for k in range(4)])
    from facemap import nr as nf
    S = Slots(Y, 'long')
    rec['store'] = dict(kept_least=S.kept_least, cut_most=S.cut_most, cut_sets=S.cut_sets, handed=S.handed, levels=len(S.lv))
    S.T0 = S.last_rows = S.rowid = S.rowblk = None
    for v in S.lv:
        v.M = [(q_[0], None, q_[2], q_[3], None if q_[4] is None else True) for q_ in v.M]
    rec['loops'] = []
    print(name, 'width %.2e axis %d n %d leaves %d into room %d (rows of their own %d) inside %d sets %d' % (l, ax, n, nl, len(parts), len(hit), rec['leaves_inside'], P.fo.ns), 'direct', ' '.join('%.0e' % z for z in apart), 'last %.0e %.0e' % (max(h1['last'], g1['last']), max(rec['direct']['second'])), 'leak moves', ' '.join('%.0e' % z for z in rec['leak_control']['moved']), '%.0f s' % (time.time() - t0), flush=True)
    best = u2.astype(float) if max(rec['direct']['second']) <= max(h1['last'], g1['last']) else u1.astype(float)
    for k, nm in enumerate(('body', 'lift', 'unit', 'press')):
        DU = S.Dx(best[:, [k]])
        tr = dict(DU=DU, size=nf(DU))
        fn = np.maximum(nf(f[:, [k]]), nf(A.T @ (A @ best[:, [k]])))
        U, H, hit_, big = jl.loop(S, Y, P, f[:, [k]], (y[:, [k]], m[:, [k]]), 60, tr, fn)
        j = hit_ if hit_ is not None else len(H) - 1
        z = H[j]
        rl = float(np.sqrt(((sc[:, None] * two.mul(R, d[:, [k]] - two.mul(C0, U.astype(LD))).astype(float))**2).sum()) / size[k])
        o = dict(load=nm, stop=hit_, steps=len(H) - 1, err=max(z['err']), rows=z['rows'], energy=z['energy'], whole=z['whole'], diag=z['diag'], my_rows=rl, flow=flow(U, k) / own / size[k], flow_direct=flow(best[:, [k]], k) / own / size[k], flow_raw=flow(U, k), end_err=max(H[-1]['err']))
        if o['err'] > 1e-7:
            o['functional'] = two.functional(A, C0, f[:, [k]], d[:, [k]], u2[:, [k]], p2[:, [k]], U, p2[:, [k]])
        rec['loops'].append(o)
        print('   %-5s stop %s at %d true %.1e | reads energy %.0e rows %.0e whole %.0e diag %.0e | flow into the room %.1e (direct %.1e), all rows %.1e' % (nm, hit_, j, o['err'], z['energy'], z['rows'], z['whole'], z['diag'], o['flow'], o['flow_direct'], rl), o.get('functional', ''), flush=True)
    rec['seconds'], rec['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    json.dump(rec, open('%s/%s.json' % (out, name.replace(':', '_').replace(',', '-')), 'w'), default=float)
    print('   %.0f s %.1f GiB' % (rec['seconds'], rec['peak']), flush=True)


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    for q in sys.argv[2:]:
        try:
            one(q, sys.argv[1])
        except Exception:
            print(q, 'BROKE')
            traceback.print_exc()
            json.dump(dict(case=q, broke=traceback.format_exc()[-800:]), open('%s/%s.json' % (sys.argv[1], q.replace(':', '_').replace(',', '-')), 'w'))
