"""python case.py NAME OUT [h L m]: one pose, the double loop and the single-precision arrangements side by side."""
import json, os, resource, sys, time
import numpy as np
from geom import Rig, pose
from disc import Disc
from levels import Solver
from loop import Sys, block_cg, count, direct
import single as sp4
import stages


def rig(name, h, L, m):
    if name[0] == 'p':
        q, g = name[1:].split('_')
        return Rig(*pose(int(q)), 4 - float(g), h, L, m)
    c = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'xcases.json')))[name]
    return Rig(c['off'], c['d'], c['ecc'], h, L, m)


def main(name, out, h=1.0, L=3, m=3.0):
    t0 = time.time()
    log = lambda *a: print('[%6.1f]' % (time.time() - t0), *a, flush=True)
    dc = Disc(rig(name, h, L, m))
    dc.assemble()
    sv = Solver(dc, lambda *a: None)
    S = Sys(sv)
    log('set up', dc.n)
    rec = dict(name=name, n=dc.n, bytes=sv.bytes(), numbers=stages.bytes_of(sv), stages=stages.count(sv),
               least_kept=min(s['smallest_kept'] for s in sv.stats if 'smallest_kept' in s), most_restoring=max(s['most_restoring'] for s in sv.stats if 'merged' in s))
    log({k: v for k, v in rec['stages'].items() if k not in ('list',)})
    Ud, pd, info = direct(S, dc.F, dc.G, log)
    W = sp4.Watch(S, dc, Ud)
    rec['direct'] = dict(info, **W(Ud, pd))
    rec['arms'] = {}

    def put(k, r):
        H = r['H']
        r['steps8'] = count(H, 'whole')
        r['run'] = len(H) - 1
        rec['arms'][k] = r
        e = H[-1]
        q = H[r['steps8']] if r['steps8'] is not None else e
        log('%-7s steps %s run %d | end whole %.1e rows %.1e energy %.1e drag %.1e | least whole %.1e worst rows %.1e | at stop energy %.1e drag %.1e %s' % (
            k, r['steps8'], r['run'], e['whole'], e['rows'], e['energy'], e['drag'], min(x['whole'] for x in H), max(x['rows'] for x in H), q.get('energy', 0), q.get('drag', 0),
            {a: b for a, b in r.items() if a not in ('H', 'steps8', 'run')}))
        with open(out, 'w') as f:
            json.dump(rec, f, default=lambda o: o.item())
    U, p, H = block_cg(S, dc.F, dc.G, keep=False)
    put('asis', dict(H=[{k: x[k] for k in ('whole', 'scaled', 'rows')} for x in H[:-1]] + [W(U, p)]))
    put('base', sp4.loop(S, W, sv.cycle))
    sg = sp4.Single(sv)
    rec['rounding'] = sp4.rounding(sg)
    for r in rec['rounding']:
        log({k: v if isinstance(v, int) else float('%.2e' % v) for k, v in r.items() if k != 'off'})
    put('baseR', sp4.loop(S, W, lambda r: (lambda z: z - sv.tree(S.pj(S.B @ z)))(sv.cycle(r))))
    rec['represent'] = W((Ud / sg.u0).astype(np.float32) * sg.u0, pd)
    log('the direct answer rounded to single', rec['represent'])
    put('naive', sp4.loop(S, W, sp4.naive(sg)))
    put('A1', sp4.loop(S, W, sp4.repaired(sg, S)))
    put('A1d', sp4.loop(S, W, sp4.repaired(sp4.Marked(sv, [set(r['off']) for r in rec['rounding']]), S)))
    im = sp4.Images(sv)
    rec['numbers'].update(im.numbers())
    rec['stages_images'] = stages.count(sv, im)
    put('A2', sp4.loop(S, W, sp4.images(im)))
    rep = lambda f: (lambda r: (lambda z: z - sv.tree(S.pj(S.B @ z)))(f(r)))
    put('A2R', sp4.loop(S, W, rep(sp4.images(im))))
    put('A3', sp4.outer(sg, S, W, inner=4))
    put('all32', sp4.all_single(sg, S, W))
    # one more part in single, the rest as in A2 with its repair (the repair's own map: as in A2R)
    for q in ('residual', 'projection', 'image', 'solution'):
        put('s:' + q, sp4.loop(S, W, rep(sp4.images(im)), limit=30, sg=sg, one=q))
    put('s:kernels', sp4.loop(S, W, rep(sp4.images(im, sg, 'kernels')), limit=30))
    put('s:correction', sp4.loop(S, W, sp4.images(im, sg, 'correction'), limit=30))
    put('s:tree', sp4.loop(S, W, sp4.repaired_images(im, sg, S), limit=30))
    keep = sv.patch
    sv.patch = [[pt[j] for j in np.argsort(stages.colour(pt, len(l.cells))[0], kind='stable')] for pt, l in zip(keep, sv.lv)]
    put('col', sp4.loop(S, W, sv.cycle))
    sv.patch = keep
    rec['peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    with open(out, 'w') as f:
        json.dump(rec, f, default=lambda o: o.item())
    log('done', rec['numbers'], rec['peak_bytes'])


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], *(float(a[3]), int(a[4]), float(a[5])) if len(a) > 3 else ())
