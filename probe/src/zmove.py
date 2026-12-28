"""zmove.py OUT key=value: a level box moving along z over the middle of a box room, implicit steps, own staggered boxes (a quarter solved, as mac.py).
The grid lines lie on the box's faces at every step of the path and never move, so the old speed is never interpolated. Force: reaction on the body's nodes, so it holds for a stopped body too."""
import json, resource, sys, time
import numpy as np, scipy.sparse as sp
from mac import Chol, seg


def lines(L, faces, m, d0):
    """[0, L] cut at every place a face of the body visits, each part graded to both ends: the lines never move, so the old speed needs no reading at new places"""
    p = [0.] + sorted(faces) + [L]; q = [p[0]]
    for x in p[1:]:
        if x - q[-1] > 1e-9: q.append(x)
        else: q[-1] = x
    o = [np.zeros(1)]
    for u, v in zip(q[:-1], q[1:]):
        s = v - u; k = max(2, 2 * int(np.ceil(m * min(1., (s / .6) ** .4) - .2))); o.append(u + seg(s, k, min(d0, s / k), 'both')[1:])
        o[-1][-1] = v
    return np.concatenate(o)


def grid(half, room, zs, m, d0):
    a, b, c = half; X, Y, Z = room; f = lambda L: min(d0, L / 8); j = lambda p, q: np.concatenate([p, q[1:]])
    return [j(seg(a, m, f(a), 'hi'), a + seg(X - a, 2 * m, f((X - a) / 2), 'both')), j(seg(b, m, f(b), 'hi'), b + seg(Y - b, 2 * m, f((Y - b) / 2), 'both')), lines(Z, [z + e * c for z in zs for e in (-1, 1)], m, d0)]


def step(g, half, z, V, k2, old, tol=1e-9):
    """old: speeds of the step before on this grid (3 arrays) or None. Returns speeds, force along z, loss"""
    a, b, c = half; d = [np.diff(q) for q in g]; n = tuple(len(q) for q in d); mid = [(q[1:] + q[:-1]) / 2 for q in g]; C = np.meshgrid(*mid, indexing='ij'); solid = (C[0] < a) & (C[1] < b) & (abs(C[2] - z) < c); D = np.meshgrid(*d, indexing='ij'); vol = D[0] * D[1] * D[2]
    fl = ~solid; cid = -np.ones(n, int); cid[fl] = np.arange(fl.sum()); A, B, U0, Fr, Kf, On = [], [], [], [], [], []
    for q in range(3):
        shp = tuple(n[l] + (l == q) for l in range(3)); num = np.arange(np.prod(shp)).reshape(shp); N = num.size; nl = num[tuple(slice(0, n[l]) if l == q else slice(None) for l in range(3))]; nh = num[tuple(slice(1, None) if l == q else slice(None) for l in range(3))]
        I, J, W = [], [], []; dia = np.zeros(N); mass = np.zeros(N); on = np.zeros(N, bool); fix = np.zeros(N, bool)
        def link(p, r, w): I.append(p.ravel()); J.append(r.ravel()); W.append(w.ravel())
        w = vol / D[q] ** 2; link(nl[fl], nh[fl], w[fl])
        for h in (nl, nh): np.add.at(mass, h[fl], vol[fl] / 2); on[h[solid]] = True
        fix |= on
        for l in range(3):
            if l == q: continue
            s0 = tuple(slice(0, n[l] - 1) if p == l else slice(None) for p in range(3)); s1 = tuple(slice(1, None) if p == l else slice(None) for p in range(3)); both = fl[s0] & fl[s1]; one = fl[s0] ^ fl[s1]
            for P, Q in ((s0, s1), (s1, s0)):                     # half a face from each fluid cell, so that unequal volumes count right
                k = fl[P]; ar = vol[P] / D[l][P] / 2; dd = np.where(fl[Q], (D[l][P] + D[l][Q]) / 2, D[l][P] / 2)
                wt = np.where(both, .5, 1.) * ar / dd
                for h in (nl, nh): link(h[P][k], h[Q][k], wt[k])
            for e, zz in ((0, 0), (n[l] - 1, 1)):
                if zz == 0 and l < 2: continue
                s2 = tuple(slice(e, e + 1) if p == l else slice(None) for p in range(3)); k = fl[s2]
                for h in (nl, nh): np.add.at(dia, h[s2][k], (vol[s2] / D[l][s2] / 2 / (D[l][s2] / 2))[k])
        for e in (0, -1): fix[np.take(num, e, q).ravel()] = True
        I, J, W = map(np.concatenate, (I, J, W)); K = sp.coo_matrix((np.concatenate([W, W, -W, -W]), (np.concatenate([I, J, I, J]), np.concatenate([I, J, J, I]))), (N, N)).tocsr() + sp.diags(dia); fr = np.flatnonzero(~fix & (mass > 0))
        ar = (vol / D[q])[fl]; Bq = sp.coo_matrix((np.concatenate([ar, -ar]), (np.concatenate([cid[fl]] * 2), np.concatenate([nh[fl], nl[fl]]))), (fl.sum(), N)).tocsr()
        U0.append(np.where(on, V if q == 2 else 0., 0.)); On.append(on); Fr.append(fr); Kf.append((K, mass)); A.append(Chol((K + sp.diags(k2 * mass))[fr][:, fr].tocsr())); B.append((Bq, Bq[:, fr], mass[fr]))
    vf = vol[fl]; Lp = None
    if k2: P = sum(q[1] @ sp.diags(1 / q[2]) @ q[1].T for q in B).tocsr(); Lp = Chol((P + sp.diags(1e-12 * P.diagonal())).tocsr())
    pr = lambda x: x - x.mean(); prec = lambda r: pr(r / vf + (k2 * Lp(r) if k2 else 0)); w0 = [np.zeros(len(u)) if old is None else o.ravel() for u, o in zip(U0, old or [None] * 3)]
    x0 = [s((k2 * (m * o) - (K + sp.diags(k2 * m)) @ u)[fr]) for s, (K, m), u, fr, o in zip(A, Kf, U0, Fr, w0)]; r = pr(sum(q[1] @ x for q, x in zip(B, x0)) + sum(q[0] @ u for q, u in zip(B, U0)))
    p = np.zeros(len(vf)); y = prec(r); s = y.copy(); rz = rz0 = r @ y; it = 0
    while rz > tol ** 2 * rz0 and it < 400: q = sum(b_[1] @ a_(b_[1].T @ s) for a_, b_ in zip(A, B)); al = rz / (s @ q); p += al * s; r = pr(r - al * q); y = prec(r); rn = r @ y; s = y + rn / rz * s; rz = rn; it += 1
    w = []
    for u, fr, x, a_, b_ in zip(U0, Fr, x0, A, B): v = u.copy(); v[fr] = x - a_(b_[1].T @ p); w.append(v)
    K, m = Kf[2]; F = 4 * float((K @ w[2] + k2 * m * (w[2] - w0[2]) + B[2][0].T @ p)[On[2]].sum()); loss = 4 * sum(float(v @ (K @ v)) for v, (K, _) in zip(w, Kf))
    for q in A + ([Lp] if Lp else []): q.free()
    return [v.reshape(tuple(n[l] + (l == q) for l in range(3))) for q, v in enumerate(w)], F, loss, it, int(fl.sum())


if __name__ == '__main__':
    a = dict(half='.75,.6,.5', room='2.5,2,4', z='1.5', rho='1000', dts='.01*4', v='1', sch='', lev='8,12', d0='.003', start='slow'); a.update(q.split('=', 1) for q in sys.argv[2:]); vec = lambda t: [float(x) for x in t.split(',')]
    lst = lambda t: [float(v) for q in t.split('_') for v in [q.split('*')[0]] * int((q.split('*') + ['1'])[1])]; out = []; half, room, rho, v = vec(a['half']), vec(a['room']), float(a['rho']), float(a['v']); dts = lst(a['dts']); sch = lst(a['sch']) if a['sch'] else [1.] * len(dts)
    for m in vec(a['lev']):
        m = int(m); z = float(a['z']); d0 = float(a['d0']); w = None; o = dict(args=a, lev=m, F=[], loss=[], z=[]); out.append(o); T = time.time(); zs = z + v * np.concatenate([[0], np.cumsum(np.array(dts) * sch)]); g = grid(half, room, zs, m, d0)
        if a['start'] == 'slow': w, F, L, it, nc = step(g, half, z, v * sch[0], 0., None); o['F0'] = F; print('lev', m, 'rest', F, L, it, nc, flush=True)
        for dt, s in zip(dts, sch):
            z = z + dt * s * v; w, F, L, it, nc = step(g, half, z, v * s, rho / dt, w)
            o['F'].append(F); o['loss'].append(L); o['z'].append(z); o['sec'] = time.time() - T; o['peak'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6; json.dump(out, open(sys.argv[1], 'w')); print('lev', m, 'z %.5f' % z, 'F %.4f loss %.4f it %d cells %d sec %.0f peak %.2f' % (F, L, it, nc, o['sec'], o['peak']), flush=True)
