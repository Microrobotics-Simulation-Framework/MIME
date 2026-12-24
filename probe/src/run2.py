"""python run2.py CASE --h 1 --hw 1.5,.75,.375 --lw 1 --alpha 0 --fields 1 --out F : second code, one converged system. NG, NQ from the environment."""
import argparse, json, time, resource, os
import numpy as np
from geom import Rig, NG, NQ
from disc import Disc, lattice_eval
from levels import leaf_level
from loop import Sys, Direct
from cases import CASES
from exact import Exact
from post import local, against


def system(c, h, hws, lw, keep=False, mass=False):
    rig = Rig(c['off'], c['d'], c['ecc'], h, hws, lw)
    dc = Disc(rig)
    dc.assemble(mass, keep)
    return rig, dc


def iterate(dc, Ds, log):
    """the second code's own loop, unchanged (loop0.py, levels.py), against the converged matrix."""
    from levels import Solver
    import loop0
    sv = Solver(dc, log)
    S = loop0.Sys(sv)
    U, p, H = loop0.block_cg(S, dc.F, dc.G, limit=45, log=log, keep=False)
    nD, out = np.linalg.norm(Ds), []
    for k, x in enumerate(H):
        e = np.linalg.eigvalsh((x['E'] + x['E'].T) / 2 + dc.D0 - Ds) / nD
        out.append(dict(k=k, whole=x['whole'], scaled=x['scaled'], rows=x['rows'], over=float(e[-1]), under=float(e[0])))
    return dict(steps=out, whole=loop0.count(H, 'whole'), scaled=loop0.count(H, 'scaled'), bytes=sv.bytes()['total'], least=loop0.least_value(S, 1))


def vertex(rig, dc, U, V):
    """h times the divergence of the discrete flow at a wall vertex, six motions."""
    V = np.array(V)
    i = np.rint((V - rig.org) * 2**rig.L / rig.h).astype(int)
    key = ('p',) + tuple(int(2 * a) for a in i)
    if key not in dc.keys:
        return None
    j = dc.keys.index(key)
    _, gw, _, gq = rig.fields(V[None])
    return ((gw[0] @ U[3 * j:3 * j + 3]) + gq[0] @ rig.V(V[None])[0]).tolist()


def fields(rig, dc, U, p, ex, d, N):
    """velocity and pressure errors against the exact flow, motion by motion in the local frame, and the pieces of the drag's error."""
    Fr, Q = local(d)
    Ul, P4 = U @ Q, dc.pj(p) @ Q
    if ex.N > N:
        ex = Exact(ex.e, N=N)
    acc = np.zeros((8, 6))
    pts = []
    for i, lf in enumerate(dc.leaves):
        X, W = lf.q
        cf = dc.cell(lf.k, lf.I)
        w, gw, qs, gq = rig.fields(X)
        v, g = lattice_eval(lf.x0, lf.h, X, True)
        ov, og = cf.own_eval(X, True)
        f = np.concatenate([v[:, cf.sh], ov], 1)
        H = dc.H[i]
        co = (H @ Ul[dc.cols[i]].reshape(H.shape[1], -1)).reshape(H.shape[0], 3, 6)
        Vp = np.einsum('nct,tj->ncj', rig.V(X), Q)
        u = np.einsum('ni,icj->ncj', w[:, None] * f, co) + qs[:, None, None] * Vp
        dv = np.einsum('ncj,nc->nj', Vp, gq)
        for k in range(3):
            dv += (w[:, None] * np.concatenate([g[k][:, cf.sh], og[k]], 1) + gw[:, k:k + 1] * f) @ co[:, k]
        q4 = np.concatenate([np.ones((len(X), 1)), (X - lf.x0) / lf.h - lf.md], 1)
        ph = -q4 @ (dc.M4[i].T @ P4[4 * i:4 * i + 4])
        pts.append((X, W, u, dv, ph))
    q = 0
    tot, buf = [], []

    def flush(buf):
        X, W, u, dv, ph = (np.concatenate(z) for z in zip(*buf))
        ue, pe = ex.field((X - rig.C0) @ Fr)
        ue = np.einsum('ab,nbj->naj', Fr, ue)
        W = W[:, None]
        tot.append(np.stack([(W * ((u - ue)**2).sum(1)).sum(0), (W * (ue**2).sum(1)).sum(0), (W * dv**2).sum(0), (W * pe * dv).sum(0),
                             (W * pe).sum(0), (W * ph).sum(0), (W * pe**2).sum(0), (W * (ph - pe)**2).sum(0), np.full(6, W.sum())]))
    for t in pts:
        buf.append(t)
        q += len(t[1])
        if q > 1500:
            flush(buf)
            buf, q = [], 0
    if buf:
        flush(buf)
    a = np.sum(tot, 0)
    vol = a[8]
    pn2 = a[6] - a[4]**2 / vol
    pe2 = a[7] - (a[5] - a[4])**2 / vol
    return dict(vel=np.sqrt(a[0] / a[1]).tolist(), div=np.sqrt(a[2]).tolist(), p_div=a[3].tolist(), press=np.sqrt(pe2 / np.where(pn2 > 1e-9, pn2, np.nan)).tolist(),
                points=int(sum(len(t[1]) for t in pts)), N=ex.N)


def main():
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A('case'), A('--h', type=float, default=1.), A('--hw', default='1.5,.75,.375'), A('--lw', type=float, default=1.), A('--iter', type=int, default=0)
    A('--fields', type=int, default=0), A('--out', default='out/x.json')
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *q: print('[%6.1f]' % (time.time() - t0), *q, flush=True)
    c = CASES[a.case]
    hws = [float(eval(x)) for x in a.hw.split(',') if x]
    rec = dict(code=2, **vars(a), NG=NG, NQ=NQ)

    def save():
        rec['wall'] = time.time() - t0
        rec['peak_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        json.dump(rec, open(a.out, 'w'), indent=0, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    rig, dc = system(c, a.h, hws, a.lw, bool(a.fields))
    lv = dc.leaves
    rec.update(n=dc.n, pieces=[sum(l.k == k for l in lv) for k in range(rig.L + 1)], regions=[(o, n) for o, n in zip(rig.o, rig.n)],
               smallest=min(l.vol / l.h**3 for l in lv), volume=sum(l.vol for l in lv) / (4 / 3 * np.pi * 316) - 1)
    log('assembled', rec['n'], rec['pieces'])
    save()
    S = Sys(leaf_level(dc), dc.pj)
    X = Direct(S, log)
    U, p, info = X.solve(dc.F, dc.G)
    rec['solve'] = dict(info, **X.info)
    X.free()
    log('solved', info)
    DU = S.l.Dx(U)
    E = dc.D0 - dc.F.T @ U - U.T @ dc.F + DU.T @ DU
    R = dc.D0 - dc.F.T @ U - dc.G.T @ p
    Ds = (E + E.T) / 2
    nD = np.linalg.norm(Ds)
    rec.update(D=Ds, asym_energy=np.linalg.norm(E - E.T) / nD, asym_react=np.linalg.norm(R - R.T) / nD, react_minus_energy=np.linalg.norm(R - Ds) / nD,
               rows=float((np.linalg.norm(dc.pj(S.B @ U) - dc.G, axis=0) / np.linalg.norm(dc.G, axis=0)).max()))
    ex = Exact(c['ecc']) if c['ecc'] else None
    if ex:
        rec['exact_miss'] = ex.miss
        rec['err'] = against(Ds, c['d'], ex)
        log("errors", {k: float(v) for k, v in rec["err"].items() if k != "diag"})
        save()
        if a.fields:
            f = rec['fields'] = fields(rig, dc, U, p, ex, c['d'], 240)
            s2 = np.diag(ex.R)
            f['p_div'] = (np.array(f['p_div']) / s2).tolist()
            f['energy'] = np.sqrt(np.maximum(np.array(rec['err']['diag']) - 2 * np.array(f['p_div']), 0)).tolist()
            log('fields', f)
    if 'vertex' in c:
        rec['vertex_div'] = vertex(rig, dc, U, c['vertex'])
    rec['mult'] = np.linalg.norm(dc.pj(p), axis=0) / np.sqrt(np.diag(Ds))
    if a.iter:
        save()
        rec['loop'] = iterate(dc, Ds, log)
    save()
    log('done', rec['peak_gib'])


if __name__ == '__main__':
    main()
