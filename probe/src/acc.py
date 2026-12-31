"""acc.py SCENE arms=ridge:kind:carry,...: marches with other rules beside the on/off rule: greatest difference of the forces, % of the holding force, from t .3 on; false energy; unknowns"""
import sys, json, os, time, numpy as np, sc, jm
def main(a):
    o = dict(v.split('=') for v in a[1:]); tag = o.pop('out', 'a-' + '-'.join(a).replace('=', '').replace(':', '_')); L = [v.split(':') for v in o.pop('arms').split(',')]; dt = float(o.pop('dt', .05)); T = float(o.pop('T', 1.)); d = sc.load(a[0]); os.makedirs('out', exist_ok=True); A = {}
    for v in [['0', 'diag', 'old']] + L:
        g = ':'.join(v)
        st = time.time(); s, p, r, _ = sc.form(d, dict(o)); R = jm.Go(s, dt, p, r, float(v[0]) * (s.H / .25)**2 if v[1] == 'law' else float(v[0]), kind=v[1], carry=v[2], agree=float(v[3]) if len(v) > 3 else 0.).run(T); A[g] = [dict(t=(i + 1) * dt, F=v['F'].tolist(), rise=v['rise'], n=v['n'], E=v['E'], false=v['false'], W=v['W'], loss=v['l1'] + v['l2']) for i, v in enumerate(R)]; F = np.array([v['F'] for v in R]).reshape(-1, s.nbod, 3); W = np.mean([abs(v['W']) for v in R]); k = np.arange(1, len(R) + 1) * dt > .299
        if g == '0:diag:old': F0 = F; hold = np.median(np.hypot(F[k][..., 0], F[k][..., 1]), 0); tq = np.median(abs(F[k][..., 2]), 0)
        D = F - F0; print(tag, g, 'n %d-%d' % (min(v['n'] for v in R), max(v['n'] for v in R)), 'off by, %% of holding: worst %s mean %s torque %s' % tuple(np.round(100 * v, 4) for v in ((np.hypot(D[k][..., 0], D[k][..., 1]) / hold).max(0), (np.hypot(D[k][..., 0], D[k][..., 1]) / hold).mean(0), (abs(D[k][..., 2]) / tq).max(0))), 'false %.1e, ordinary energy alone %.1e' % (max(v['false'] for v in R) / W, max(v['rise'] for v in R) / W), 'sec %.0f GB %.2f' % (time.time() - st, jm.gb()), flush=True); json.dump(A, open('out/%s.json' % tag, 'w'))
if __name__ == '__main__': main(sys.argv[1:])
