"""driver: python run.py MODE SHAPE LEVEL NPOSE SEED [N]"""
import sys, json, math
import numpy as np
import cv


def check(res, bins=None):
    """closure over all cells. returns dict of worst numbers and V per cell"""
    w1 = wm = wv = wrel = 0.0
    V = {}
    vmin = 1.0; fmin = 1.0; ncut = 0
    for cell in cv.all_cells(res):
        R, sc = cv.cell_sums(res, cell)
        v3 = np.array([R[1, 0], R[2, 1], R[3, 2]])
        v = v3.mean(); V[cell] = v
        if cell in res['W']:
            ncut += 1
            e1 = np.abs(R[0]).max()
            off = R[1:].copy(); off[np.arange(3), np.arange(3)] = 0.0
            em = np.abs(off).max(); ev = np.abs(v3 - v).max()
            w1 = max(w1, e1); wm = max(wm, em); wv = max(wv, ev)
            tot = max(e1, em, ev)
            if sc > 0: wrel = max(wrel, tot / sc)
            if bins is not None:
                b = int(math.floor(math.log10(max(abs(v), 1e-30)) / 2))
                o = bins.setdefault(b, [0, 0.0, 0.0]); o[0] += 1; o[1] = max(o[1], tot); o[2] = max(o[2], tot / sc if sc > 0 else 0.0)
        vmin = min(vmin, v); fmin = min(fmin, 1 - v)
    return dict(c1=w1, cm=wm, cv=wv, crel=wrel, vmin=vmin, fmin=fmin, ncut=ncut, V=V)


def flux(res, cell, Uv, om):
    W = res['W'].get(cell)
    if W is None: return 0.0
    T = np.array([W[2, 2] - W[3, 1], W[3, 0] - W[1, 2], W[1, 1] - W[2, 0]])
    return float(Uv @ W[0] + om @ T)


def main():
    mode, shape, level, npose, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    n = int(sys.argv[6]) if len(sys.argv) > 6 else 12
    rng = np.random.default_rng(seed)
    body = cv.make_body(shape, level, flat=(mode == 'flat'))
    bv = cv.body_volume(body, body['verts'], body['mids'])
    print(json.dumps(dict(mode=mode, shape=shape, level=level, n=n, tris=len(body['tris']), bodyvol=bv, truevol=body['vol'],
                          volerr=bv / body['vol'] - 1, dist=cv.body_dist(body))), flush=True)
    if mode in ('rand', 'flat'):
        bins = {}; agg = dict(c1=0, cm=0, cv=0, crel=0, vmin=1, fmin=1, ncut=0, tot=0, bad=0, arcs=0, nodes=0, cross=0)
        for ip in range(npose):
            Rm, tr = cv.rand_pose(rng)
            res = cv.cut(body, Rm, tr, n)
            ch = check(res, bins)
            tot = abs(sum(ch['V'].values()) - bv)
            for k in ('c1', 'cm', 'cv', 'crel'): agg[k] = max(agg[k], ch[k])
            agg['vmin'] = min(agg['vmin'], ch['vmin']); agg['fmin'] = min(agg['fmin'], ch['fmin'])
            agg['ncut'] += ch['ncut']; agg['tot'] = max(agg['tot'], tot)
            for k in ('bad', 'arcs', 'nodes', 'cross'): agg[k] += res['stat'][k]
            print(json.dumps(dict(pose=ip, c1=ch['c1'], cm=ch['cm'], cv=ch['cv'], crel=ch['crel'], vmin=ch['vmin'], fmin=ch['fmin'],
                                  ncut=ch['ncut'], tot=tot, stat=res['stat'])), flush=True)
        print(json.dumps(dict(summary=agg, bins={str(k): v for k, v in sorted(bins.items())})), flush=True)
    elif mode == 'nodes':
        # way (b): the same sums with few nodes, against n = 16
        for ip in range(npose):
            Rm, tr = cv.rand_pose(rng)
            ref = check(cv.cut(body, Rm, tr, 16))
            for nn in (2, 3, 4, 6, 8, 12):
                res = cv.cut(body, Rm, tr, nn)
                ch = check(res)
                dv = max(abs(ch['V'][c] - ref['V'][c]) for c in ref['V'])
                neg = sum(1 for c in ch['V'] if ch['V'][c] < -1e-13 or ch['V'][c] > 1 + 1e-13)
                print(json.dumps(dict(pose=ip, n=nn, c1=ch['c1'], cm=ch['cm'], cv=ch['cv'], dV=dv, vmin=ch['vmin'], fmin=ch['fmin'], neg=neg)), flush=True)
    elif mode == 'rate':
        h = 2e-4
        for ip in range(npose):
            Rm, tr = cv.rand_pose(rng)
            Uv = rng.normal(size=3); Uv /= np.linalg.norm(Uv)
            om = rng.normal(size=3); om *= 0.3 / np.linalg.norm(om)
            runs = {}
            for k in (-2, -1, 0, 1, 2):
                Rk = cv.rot(om, k * h * np.linalg.norm(om)) @ Rm
                runs[k] = cv.cut(body, Rk, cv.rot(om, k * h * np.linalg.norm(om)) @ tr + k * h * Uv, n)
            chs = {k: check(runs[k]) for k in runs}
            worst = 0.0; nread = 0; nev = 0; worst_ev = 0.0
            # an event: the cell's count of crossings on its lattice lines or its arcs changes in the stencil
            def sig(res, cell):
                s = []
                for a in range(3):
                    b = (a + 1) % 3; c = (a + 2) % 3
                    for lev in (cell[a], cell[a] + 1):
                        s.append((a, lev, cell[b], cell[c]) in res['F'])
                        for jj in (cell[b], cell[b] + 1):
                            s.append(sum(1 for z, _ in res['lines'].get((c, lev, jj), ()) if cell[c] <= z < cell[c] + 1))
                return tuple(s)
            for cell in runs[0]['W']:
                Vs = [chs[k]['V'].get(cell, 0.0) for k in (-2, -1, 1, 2)]
                rate = (Vs[0] - 8 * Vs[1] + 8 * Vs[2] - Vs[3]) / (12 * h)
                d = abs(rate - flux(runs[0], cell, Uv, om))
                sg = sig(runs[0], cell)
                if all(sig(runs[k], cell) == sg for k in (-2, -1, 1, 2)):
                    nread += 1; worst = max(worst, d)
                else:
                    nev += 1; worst_ev = max(worst_ev, d)
            # control: a wrong flux (wall numbers of a pose shifted by 1e-6) must be seen
            res6 = cv.cut(body, Rm, tr + 1e-6 * Uv, n)
            ctl = max(abs(flux(res6, c, Uv, om) - flux(runs[0], c, Uv, om)) for c in runs[0]['W'])
            print(json.dumps(dict(pose=ip, worst=worst, nread=nread, nev=nev, worst_ev=worst_ev, flux_shift_1e6=ctl)), flush=True)
    elif mode == 'plant':
        Rm, tr = cv.rand_pose(rng)
        base = check(cv.cut(body, Rm, tr, n))
        nt = len(body['tris'])
        for dl in (1e-6, 1e-9, 1e-12):
            seen = 0; tried = 0; least = 1.0
            for ip in range(npose):
                pl = (int(rng.integers(nt)), int(rng.integers(3)), int(rng.integers(3)), dl)
                res = cv.cut(body, Rm, tr, n, plant=pl)
                if res['stat'].get('planted', 1) == 0: continue
                ch = check(res)
                m = max(ch['c1'], ch['cm'], ch['cv'])
                if m == max(base['c1'], base['cm'], base['cv']): continue   # no cut on that edge: nothing planted
                tried += 1; seen += m > 1e-12; least = min(least, m)
            print(json.dumps(dict(plant=dl, tried=tried, seen=seen, least=least, clean=max(base['c1'], base['cm'], base['cv']))), flush=True)
    elif mode == 'sliver':
        # the replaced body's own top point along x a height eps over a lattice plane
        for ip in range(npose):
            Rm, tr = cv.rand_pose(rng)
            verts = body['verts'] @ Rm.T; mids = body['mids'] @ Rm.T
            top = -1e9
            for t in body['tris']:
                co = cv.tri_coefs(body, verts, mids, t)[:, 0]
                cand = [(0, 0), (1, 0), (0, 1)]
                Hd = 4 * co[3] * co[5] - co[4] ** 2
                if Hd != 0:
                    u = (-co[1] * 2 * co[5] + co[2] * co[4]) / Hd; v = (-co[2] * 2 * co[3] + co[1] * co[4]) / Hd
                    if u >= 0 and v >= 0 and u + v <= 1: cand.append((u, v))
                if co[3] != 0: cand.append((min(max(-co[1] / (2 * co[3]), 0), 1), 0))
                if co[5] != 0: cand.append((0, min(max(-co[2] / (2 * co[5]), 0), 1)))
                den = 2 * (co[3] - co[4] + co[5])
                if den != 0:
                    s = min(max((2 * co[3] + co[1] - co[4] - co[2]) / den, 0), 1); cand.append((1 - s, s))
                for u, v in cand:
                    top = max(top, co[0] + co[1] * u + co[2] * v + co[3] * u * u + co[4] * u * v + co[5] * v * v)
            for eps in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
                t2 = tr.copy(); t2[0] = 4.0 + eps - top
                res = cv.cut(body, Rm, t2, n)
                ch = check(res)
                caps = [(c, ch['V'][c]) for c in res['W'] if c[0] == 4]
                out = []
                for c, v in caps:
                    R, sc = cv.cell_sums(res, c)
                    out.append(dict(V=v, V_over_eps2=v / eps ** 2, face=sc, c1=float(np.abs(R[0]).max()), spread=float(np.ptp([R[1, 0], R[2, 1], R[3, 2]]))))
                print(json.dumps(dict(pose=ip, eps=eps, top=top, caps=out, c1=ch['c1'], cv=ch['cv'], vmin=ch['vmin'], bad=res['stat']['bad'])), flush=True)


main()
