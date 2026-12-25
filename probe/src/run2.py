"""run2.py OUT.jsonl key=value ... CASE@WHERE ...: every arm at every pose. keys: h, arms, backs, L"""
import json, sys, time, traceback
import numpy as np
import sysm, lev2, truth
from maps import Map, Failed, cg, asym, own_part
nr = np.linalg.norm


def region(name, L):
    """L levels about the gap"""
    if not L:
        return None
    k, *z = name.split(':')
    c = np.array((7.83 - float(z[0]) / 2, 3.9) if k == 'two' else (3.9, 6.05) if k == 'pot' else (5.4, 5.5))
    return lambda p, X, hp: (abs(X - p.g.L(c)) < 1.6 * hp).all(1)


def main(out, name, where, h=1.0, arms='cell/cut/tree/flow/flowp', backs=1, L=0, tag='', rest=''):
    lev2.REST = (rest.split(':')[0], float(rest.split(':')[1])) if rest else None
    t0 = time.time()
    sy = sysm.Sys2(name, where, h, region(name, L), int(L))
    sv = lev2.Solver(sy, lambda *a: None)
    mg = [x for x in sv.stats if 'short' in x]
    o = dict(case=name, where=where, h=h, L=int(L), tag=tag, rest=rest, backs=int(backs), n=sy.n, leaves=sy.nl, parts=sy.m, levels=len(sv.lv), least_piece=float(sy.p.pc.min()), short=sum(x['short'] for x in mg), restoring=max(x['most_restoring'] for x in mg),
             bytes=sv.bytes()['total'], arms={})
    Q = own_part(sy)
    try:
        cut = Map(sy, 'cut', Q)
    except Failed as x:
        cut = None
        o['cut_failed'] = str(x)
    # loads
    r = np.random.default_rng(7)
    root = np.sqrt(sy.diag)[:, None]
    zero, z1, z2 = np.zeros((sy.n, 1)), np.zeros((sy.m, 1)), np.zeros((2 * sy.nl, 1))
    uw = r.standard_normal((sy.n, 1)) * np.sqrt(sy.di)[:, None]
    LD = dict(body=(r.standard_normal((sy.n, 1)) * root, z1, z2), lift=(zero, sy.F @ uw, sy.Bm @ uw))
    if name.split(':')[0] != 'open':
        c = sy.p.g.W((sy.p.ext[:, [0, 2]] + sy.p.ext[:, [1, 3]]) / 2)
        full = sy.p.pc > .3
        A, B = ((3.9, 1.5), (3.9, 6.5)) if name[0] == 't' else ((3.9, 3.8), (.9, 7.2))
        a, b = [int(np.nonzero(full)[0][np.argmin(nr(c[full] - np.array(q), axis=1))]) for q in (A, B)]
        ps = np.zeros((sy.m, 1))                                    # one unit along a way through the wet parts: whole numbers
        prev, todo = {a: None}, [a]
        for i in todo:
            for e in np.nonzero((sy.ends == i).any(1))[0]:
                j = int(sy.ends[e].sum() - i)
                if j not in prev:
                    prev[j] = (i, e)
                    todo.append(j)
        j = b
        while prev[j] is not None:
            i, e = prev[j]
            ps[e] = 1.0 if sy.ends[e, 0] == i else -1.0
            j = i
        LD['flux'] = (zero, ps, z2)
    ref = {}
    o['ref'] = {}
    if cut is not None:
        sol = truth.factor(sy, cut)
        for q, (f, ps, gm) in LD.items():
            u, inf = truth.answer(sy, cut, f, ps, gm, solve=sol)
            ref[q], o['ref'][q] = sy.A @ u, inf
    for a in arms.split('/'):
        try:
            mp = cut if a == 'cut' else Map(sy, a, Q)
            if mp is None:
                raise Failed(o['cut_failed'])
        except Failed as x:
            o['arms'][a] = dict(failed=str(x)[:80])
            print(name, where, a, 'FAILED', x, flush=True)
            continue
        rec = o['arms'][a] = dict(asym=asym(sy, sv, mp, backs=int(backs)), **mp.info)
        for q, (f, ps, gm) in LD.items():
            U, H, end = cg(sy, sv, mp, f, ps, gm, ref=ref.get(q), backs=int(backs))
            e = [x.get('err', np.nan) for x in H]
            k = len(H) - 1
            seen = H[k]['rows']
            rec[q] = dict(stop=end, est=H[k]['est'], rows=seen, err=e[k], best=float(np.nanmin(e)) if ref else None, true8=next((i for i, x in enumerate(e) if x < 1e-8), None), start=H[0]['energy'] / float(nr(ref[q])) if ref else None, hist=[(x['est'], x.get('err')) for x in H])
            v = rec[q]
            v['res'], v['neg'] = H[k]['res'], H[k]['neg']
            v['verdict'] = 'mark' if end is None or seen > 1e-8 or H[k]['neg'] or H[k]['res'] > 1e-7 else 'right' if e[k] < 1e-8 else 'SILENT'
            print(f"{name:12} {where:7} h {h:g} {a:5} {q:4} stop {end} true8 {v['true8']} err {v['err']:.1e} rows {seen:.1e} start {v['start'] or 0:.1f} {v['verdict']}", flush=True)
        print(f"{name:12} {where:7} {a:5} asym {rec['asym']:.1e} ref {[ '%.0e' % z['last'] for z in o['ref'].values()]}", flush=True)
    o['sec'] = time.time() - t0
    with open(out, 'a') as F:
        F.write(json.dumps(o, default=float) + '\n')


if __name__ == '__main__':
    kw, bad = {}, 0
    for a in sys.argv[2:]:
        if '=' in a:
            k, v = a.split('=')
            kw[k] = v if k in ('arms', 'tag', 'rest') else float(v)
    for a in sys.argv[2:]:
        if '=' not in a:
            try:
                main(sys.argv[1], *a.split('@'), **kw)
            except Exception as x:
                traceback.print_exc()
                with open(sys.argv[1], 'a') as F:
                    F.write(json.dumps(dict(case=a, error=repr(x), **kw)) + '\n')
