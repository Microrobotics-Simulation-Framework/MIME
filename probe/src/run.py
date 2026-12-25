"""python run.py OUT FAMILY S1,S2,... [key=value ...]: every solver on each case, one json line a case.
keys: r=list of penalties, f32=1 single precision arm, mass=list, spec=1 spectrum of cycle x A, drop=list of inner stops, ctl=1 controls"""
import json, sys
import numpy as np
import m2
from cases import case

out, fam, sl = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3].split(',')]
opt = dict(a.split('=') for a in sys.argv[4:])
rl = [float(x) for x in opt.get('r', '1e2,1e4,1e6,1e8').split(',')]
ml = [float(x) for x in opt.get('mass', '0').split(',')]
dl = [float(x) for x in opt.get('drop', '1e-3').split(',')]
lim = int(opt.get('limit', 240))


def summ(h, **k):
    d = dict(whole8=m2.first(h, 0, 1e-8), drag6=m2.first(h, 3, 1e-6), drag8=m2.first(h, 3, 1e-8), run=len(h) - 1, floor=min(x[0] for x in h), rows_end=h[-1][1],
             energy_read_end=h[-1][2], drag_end=h[-1][3], enerr_end=h[-1][5], **k)
    st = d['whole8'] if d['whole8'] is not None else len(h) - 1
    hh = h[2:st + 1]
    if hh and len(hh[0]) > 8:
        d.update(steps_counted=len(hh), under_energy=sum(x[6] < -1e-13 for x in hh), worst_under_energy=min(x[6] for x in hh), under_mult=sum(x[7] < -1e-13 for x in hh), worst_under_mult=min(x[7] for x in hh),
                 under_tree=sum(x[9] < -1e-13 for x in hh), worst_under_tree=min(x[9] for x in hh), tree_read_at_stop=h[st][8], energy_read_at_stop=h[st][2], mult_read_at_stop=h[st][3], rows_tree_at_stop=h[st][10], rows_at_stop=h[st][1])
    d['hist'] = [[float('%.3e' % v) for v in x] for x in h]
    return d


for s_ in sl:
    for mass in ml:
        N, rects = case(fam, s_, int(opt.get("N", 12)))
        vr = float(opt.get('visc', 1))
        md = m2.Model(N, rects, mass=mass, visc=(lambda i, j: vr if i < N // 2 else 1.0) if vr != 1 else None)
        lv = m2.Levels(md)
        Ud, pd, res = m2.direct(md)
        Ds, Dr = m2.reads(md, Ud, pd)
        mu, ck = m2.schur(md)
        rec = dict(family=fam, s=s_, mass=mass, n=md.n, rows=md.m, flux_miss=float(md.flux_miss), ref_res=res, ref_reads=float(np.linalg.norm(Ds - Dr) / np.linalg.norm(Ds)),
                   ref_rows=float(np.linalg.norm(md.G - md.pj(md.B @ Ud)) / np.linalg.norm(md.G)), Ds=np.diag(Ds).tolist(), mu_least=[float(x) for x in mu[-5:-1]], mu_top=float(mu[0]), K_least=ck,
                   cut=lv.cutn, short=len(lv.short), last_short=lv.last_short, sets=lv.nsets, own=sum(v is not None for v in md.ow.values()), leaves=len(md.leaves), runs={})
        U0 = lv.start(md.G)
        rec['start_far'] = float((np.linalg.norm(md.Dg @ (U0 - Ud), axis=0) / np.linalg.norm(md.Dg @ Ud, axis=0)).max())
        rec['start_rows'] = float(np.linalg.norm(md.G - md.pj(md.B @ U0)) / np.linalg.norm(md.G))
        see = m2.Seen(md, Ud, pd, Ds, lv); m2.inrows(md, lv, see, limit=60)
        rec['runs']['in rows'] = summ(see.h)
        for r in rl:
            wh = m2.Whole(lv, r)
            for dr in dl:
                see = m2.Seen(md, Ud, pd, Ds, lv)
                _, _, n, rounds = m2.alcg(md, wh, see, limit=lim, drop=dr)
                rec['runs']['r %g drop %g' % (r, dr)] = summ(see.h, rounds=rounds, cut=wh.cutn)
            if 'spec' in opt:
                M = wh.cycle(np.eye(md.n)); ev = np.linalg.eigvals(M @ wh.A).real
                rec['runs']['r %g drop %g' % (r, dl[0])].update(spec_least=float(ev.min()), spec_top=float(ev.max()), cycle_asym=float(np.abs(M - M.T).max() / np.abs(M).max()))
        if 'f32' in opt:
            for r in (1e2, 1e4):
                wh = m2.Whole(lv, r, dtype=np.float32); see = m2.Seen(md, Ud, pd, Ds, lv)
                _, _, n, rounds = m2.alcg(md, wh, see, limit=lim)
                rec['runs']['single r %g' % r] = summ(see.h, rounds=rounds)
        if 'mixed' in opt:
            for r in (1e2, 1e4):
                wh = m2.Whole(lv, r, fdtype=np.float32); see = m2.Seen(md, Ud, pd, Ds, lv)
                _, _, n, rounds = m2.alcg(md, wh, see, limit=lim)
                rec['runs']['mixed r %g' % r] = summ(see.h, rounds=rounds)
        if 'ld' in opt:
            for r in (1e4,):
                wh = m2.Whole(lv, r, dtype=np.longdouble); see = m2.Seen(md, Ud, pd, Ds, lv)
                _, _, n, rounds = m2.alcg(md, wh, see, limit=int(opt['ld']))
                rec['runs']['extended r %g' % r] = summ(see.h, rounds=rounds)
        if 'dual' in opt:
            for r in rl:
                for dr in (1e-3, 1e-6):
                    wh = m2.Whole(lv, r); see = m2.Seen(md, Ud, pd, Ds, lv)
                    _, _, n, rounds = m2.aldual(md, wh, see, limit=lim, drop=dr)
                    rec['runs']['dual r %g drop %g' % (r, dr)] = summ(see.h, rounds=rounds, steps=n)
        if 'ctl' in opt:
            wh = m2.Whole(lv, 0.0); see = m2.Seen(md, Ud, pd, Ds, lv)
            _, _, n, rounds = m2.alcg(md, wh, see, limit=60)
            rec['runs']['control r 0'] = summ(see.h, rounds=rounds)
            for dpl in ('coarse', 'fine'):
                wh = m2.Whole(lv, 1e4, drop_level=dpl); see = m2.Seen(md, Ud, pd, Ds, lv)
                _, _, n, rounds = m2.alcg(md, wh, see, limit=lim)
                rec['runs']['control no ' + dpl] = summ(see.h, rounds=rounds)
        if 'spec' in opt:
            M = lv.cycle(np.eye(md.n))
            # in-rows cycle on the kernel: values of Z'MZ Z'KZ with Z an orthonormal kernel basis of the rows
            Z = np.linalg.svd(md.B)[2][np.linalg.matrix_rank(md.B):].T
            ev = np.linalg.eigvals((Z.T @ M @ Z) @ (Z.T @ md.K @ Z)).real
            rec['inrows_spec'] = [float(ev.min()), float(ev.max())]
        with open(out, 'a') as f: f.write(json.dumps(rec) + '\n')
        r0 = rec['runs']
        print(fam, s_, mass, 'mu', '%.1e' % rec['mu_least'][-1], 'Kleast %.0e' % ck, 'far %.0e' % rec['start_far'], '|', ' | '.join('%s: %s/%s fl %.0e rows %.0e drag %.0e' % (k, v['whole8'], v.get('rounds'), v['floor'], v['rows_end'], v['drag_end']) for k, v in r0.items()), flush=True)
