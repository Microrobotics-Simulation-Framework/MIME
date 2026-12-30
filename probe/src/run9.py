"""run9.py TEST POINT cell=.5 dt=.05 [places=64|16] [grad=2] [zoom=1] [fault=skew]: one scene of the sheet through the two-grid form (FADE, sums on the cut pieces), rows by rec.py"""
import sys, os, json, time, resource, numpy as np
from two import Two, Box, held, turn; from rule import march
import scene9; from rec import Rec, table, append
def form(kind, cell, a=0., L=(8, 6), h0=.003, g=.8, ring=None, **k):
    """the grid's layout, once a body, the same for every body and operating point: depth = fade of 2 cells + .4 (.1 at cell 1); first cell at the surface and at every corner line .003 at cell .5, halved with the cells; growth .8 a unit of way"""
    return (Two if kind == 'disc' else Box)(L=L, H=cell, D=2 * cell + (ring if ring is not None else .1 if cell > .7 else .4), h0=h0, g=g, **k)
def main(a):
    test, pt = a[:2]; o = dict(v.split('=') for v in a[2:]); cell, dt = float(o.get('cell', .5)), float(o.get('dt', .05)); rho = scene9.POINT[pt]; A = rho / dt; kind = 'disc' if 'disc' in test else 'box'; t0 = time.time(); os.makedirs('out', exist_ok=True); rows = []; kw = {k: (int if k in ('gp', 'gt', 'gr') else float)(o[k]) for k in ('h0', 'g', 'tip', 'ring', 'gp', 'gt', 'gr') if k in o}; tag = 'FADEcut'
    if test in scene9.MARCHES:
        m = scene9.march(test, pt); s = form(kind, cell, A, rho=rho, rb=0., **kw); T = float(o.get('T', m['T'])); R = Rec(tag, test, pt, cell=cell, dt=dt); R.start(0.); sp = test.startswith('spin')
        O = march(s, dt, T, m['pose'], m['rate'], fault=o.get('fault'), **({'old': o['old']} if 'old' in o else {}))
        for r in O: R.add(r['t'], r['F'][2:] if sp else r['F'][:2], energy=r['E'], work=r['W'], spent=r['D'], handed=r['handed'], unknowns=r['n'], per_point=36, points=r['pts'], born=r['born'], dropped=r['dropped'])
        try: tr = scene9.truth(test, pt, f='1.5')
        except Exception as e: tr = None; print('no truth', e)
        row = R.row(tr); row['book'] = max(abs(r['book']) for r in O) / max(sum(r['W'] for r in O), 1e-300); row['loss_step'] = 100 * sum(r['loss'] for r in O) / sum(r['W'] for r in O); rows.append(row)
        print('t', [round(r['t'], 4) for r in O], 'F', [np.round(r['F'], 5).tolist() for r in O]); json.dump([{k: np.asarray(v).tolist() for k, v in r.items()} for r in O], open('out/%s-%s-%g-%g%s.json' % (test, pt, cell, dt, o.get('fault', '') + ''.join('-%s%s' % (k, o[k]) for k in ('ring', 'h0', 'gp', 'gr', 'gt', 'old') if k in o)), 'w'))
    else:
        s = form(kind, cell, A, **kw); Q = scene9.PLACES[test]; n = int(o.get('places', 64)); Q = Q[::max(1, len(Q) // n)]; names = ['x', 'y', 'turn'] + (['hold'] if A and test[-2:] in ('-x', '-y', '-t') else []); R = {k: Rec(tag, test + ':' + k, pt, cell=cell, dt=dt) for k in names}
        def pose(q): b = scene9.one(test, np.real(q), pt, dt).bodies[0].pose; c = np.r_[b.c, b.th]; e = 1e-6; b2 = scene9.one(test, np.real(q) + e, pt, dt).bodies[0].pose; return c + 1j * np.imag(q) * np.round((np.r_[b2.c, b2.th] - c) / e, 6) if np.iscomplexobj(q) else c
        def one(q, k):
            c = pose(q)
            if k == 'hold': S = scene9.one(test, q, pt, dt, old=True); return held(s, c, A, S.hold['V'], S.old)[:2]
            j = 'x y turn'.split().index(k); f = held(s, c, A, np.eye(3)[j]); return f[2:] if j == 2 else f[:2]
        for q in Q:
            for k in names: f = one(q, k); R[k].add(q, f, unknowns=s.nun, per_point=36, points=sum(s.npt), **({'pieces': s.pieces} if kind == 'box' else {}))
        for k in names:
            if int(o.get('zoom', 1)): R[k].zoom(lambda q: one(q, k))
            for q in Q[[3, 9]][:int(o.get('grad', 1))]: R[k].gradient(lambda q: one(q, k), q + .003, own=None if k == 'hold' else np.imag(one(q + .003 + 1e-30j, k)) / 1e-30)
            try: tr = scene9.truth(test, pt, k)
            except Exception as e: tr = None; print('no truth', k, e)
            rows.append(R[k].row(tr))
            if R[k].g: print(k, 'gradient', {i: v for i, v in R[k].g.items() if i != 'slopes'}, 'zoom', None if R[k].z is None else {i: v for i, v in R[k].z.items() if i != 'hist'})
    for r in rows: append(r, 'out/rows.jsonl')
    print(table(rows)); print('sec %.0f, GB %.2f' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
