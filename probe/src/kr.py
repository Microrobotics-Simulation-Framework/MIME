"""The guard round the fluid step on the cases of cas.py. python kr.py OUT name:key=value,... ; keys of drv.py plus g (0 none, 1 places, 2 places and h/2 x rates), eps (allowance: eps x speed x h), speed (rms speed of the centre). At every taken try the differences of centre speed and of places between one step and two halves are kept."""
import sys, json, gzip, time, numpy as np, cas, cs, drv, geo, geo3, sf, sf3, fl
_case = cas.case; cas.case = lambda n, file=None: _case(n, 'kcases.json')
def vel(r): return np.concatenate([b.vel() for b in r.B])
def main(name, p, g, eps, sp, per=1):
    t0 = time.time(); C = cas.case(name); geo3.ACROSS = geo3.ELLIPSE = True; sf.geo = geo; h0 = p['dt']; h = p['h'] or min(drv.thin(B) for B in C['bodies']) / p['k']; m = int(np.ceil(C['L'] / h - 1e-6)); h = C['L'] / m; N = int(round((p['T'] or C['T']) / h0))
    Q = [drv.body(C, i, p) for i in range(len(C['bodies']))]; push = lambda r, i, rm, Qm, t: cas.beat(C['bodies'][i], t) * Q[i][2]
    r = sf3.Run([q[0] for q in Q], [C['L']] * 2, h, h0, C['rhof'], C['mu'], cas.start(C), two=1, rg=int(p['rg']), ring=p['ring'], vac=0, push=push, tol=p['tol'], itmax=int(p['itmax']), acc=int(p['acc']), rule=int(p['rule']), nk=int(p['nk']))
    def row(r): j = [cs.mangle(q[1][1], q[3], b.x()) - cs.mangle(q[1][0], q[3], b.x()) for q, b in zip(Q, r.B)]; return [float(r.t)] + [float(z) for b, a in zip(r.B, j) for z in (*b.c, *b.V, b.L / b.I(), a)]
    W = fl.new(); out = [row(r)]; D = 2**20; t = 0; k = 0; rows = []; stop = 'end'; P = lambda r: np.concatenate([b.x() for b in r.B])
    while t < N*D:
        wh = None; k0 = k; new = None
        while k - k0 < 12 and time.time() - t0 < p['budget']:
            q = h0 / 2**k
            if wh is None: wh = fl.one(r, q, W)
            if wh is None: k += 1; continue
            a = fl.one(r, q/2, W); b = fl.one(a, q/2, W) if a is not None else None
            if b is not None:
                dx = fl.far(P(b), P(wh)); dv = fl.far(vel(b), vel(wh)); dc = float(np.abs(b.B[0].V - wh.B[0].V).max())
                if g == 0 or (dx if g == 1 else max(dx, q/2*dv)) <= eps*sp*(q if per else h0): new = b if g else wh; break
            elif g == 0: new = wh; dx = dv = dc = -1.; break
            wh = a; k += 1
        if new is None: stop = 'time' if time.time() - t0 > p['budget'] else 'no agreement in 12 halvings: ' + str(W['why'][-1:]); break
        r = new; rows.append([t/D, k, dx, dv, dc]); t += D // 2**k
        if t % D == 0: out.append(row(r))
        if k and t % (D // 2**(k-1)) == 0: k -= 1
    return dict(case=name, p=p, per=per, g=g, eps=eps, speed=sp, stop=stop, done=t/D, want=N, out=out, rows=rows, W=W, sec=time.time() - t0)
if __name__ == '__main__':
    np.seterr(all='ignore'); res = []
    for a in sys.argv[2:]:
        nm, _, q = a.partition(':'); p = dict(drv.D, nk=0); x = dict(g=0, eps=.05, speed=1., per=1)
        for z in q.split(','): k, v = z.split('='); assert k in p or k in x, k; (p if k in p else x)[k] = float(v)
        o = main(nm, p, int(x['g']), x['eps'], x['speed'], int(x['per'])); res.append(o); R = np.array([z[1:] for z in o['rows']] or [[0]*4]); print(a, o['stop'], 'done %.2f/%d' % (o['done'], o['want']), 'tries', len(R), 'deepest %d mean %.1f' % (R[:, 0].max(), R[:, 0].mean()), 'passes', o['W']['pass'], 'uns', o['W']['uns'], 'dV sum %.3g worst %.3g' % (R[:, 3].sum(), R[:, 3].max()), '%.0fs' % o['sec'], flush=True)
        with gzip.open(sys.argv[1] + '.gz', 'wt') as f: json.dump(res, f, default=float)
