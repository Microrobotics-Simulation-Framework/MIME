"""The present rule on the soft disc of cases.json: python present.py OUT.json key=value,... """
import sys, json, numpy as np, cases25 as C, carry, shapes as sh
p = json.load(open('cases.json'))['softdisc']; b = p['bodies'][0]; bd = C.soft(C.disc(tuple(b['c']), b['kw']['a']), .3, 10., b['rho']); bd.update(R=b['kw']['a'], c=tuple(b['c'])); res = []
for a in sys.argv[2:]:
    kw = {k: float(v) for k, v in (q.split('=') for q in a.split(','))}; kw['threads'] = 1
    r = carry.run(dict(eq='ns', rho=1., box=C.box(0., 14., 0., 13.), bodies=[bd], dt=.04, T=1.6, start=sh.field([(b['c'], *b['v'], b['Rc'], b['wide'])])), (.37, .21, 0.), **dict(dict(mu=p["mu"]), **kw)); o = []
    for s in r['snaps']:
        x, u = np.array(s['x']), np.array(s['u']); x, u = x[1:], u[1:]; q, V = x - x.mean(0), u.mean(0); o.append([s['t'], *V, float((q[:, 0] * u[:, 1] - q[:, 1] * u[:, 0]).sum() / (q ** 2).sum())])
    res.append(dict(kw=kw, stop=r['stop'], o=o, E=r.get('E'))); print(a, r['stop'], r['steps'], np.round(o, 5).tolist(), flush=True); json.dump(res, open(sys.argv[1], 'w'))
