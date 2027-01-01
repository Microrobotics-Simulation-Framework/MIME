"""jet.py SCENES.json NAME POINT STEP OUT.json STEPS [every]: F0's check of 31 Dec 22:40: what stage 1 alone does to two free bodies. After each settled step stage 1 is run again on the same grids with
as is: c takes the grids' speeds, each body's constant stays; shifted: the constant follows the change of speed as a common shift about the pair's middle; own: c keeps its own speeds of the bodies."""
import sys, json, numpy as np, scene10 as sc, form as fo, step as st
f, name, pt, dt, out, n = sys.argv[1:7]; dt = float(dt); d = sc.load(name, f); rho = d['rho'][pt]; F = fo.Form(d['room'], d['bodies'], rho, d['mu'], mass=sc.mass(d, rho), **(dict(n=64) if pt == 'HARD' else {})); m = st.March(F, d['q0'], push_mean=sc.push_mean(d, rho), free=[0, 1]); told = F.told; mass = sc.mass(d, rho)[:, 0]; red = mass[0]*mass[1]/mass.sum(); z0 = F.zc[1:]; rec = []
def stage1(s, dt, q1, how):
    geo = [s.mats(s.q+z*(q1-s.q), (q1-s.q)/dt, 1)[:2] for z in st.q2]; v = (q1-s.q)/dt; M1, M1o = s.mats(q1, v, 1)[1:3]; x0 = s.x; b = 2*x0-(x0 if s.xo is None else s.xo); S2 = []; film = []
    for (g, _), z in zip(geo, st.q2):
        c = x0+z*(b-x0); u = c[told].reshape(-1, 3); X = s.q+z*(q1-s.q); X = X[:, :2]-(mass[:, None]*X[:, :2]).sum(0)/mass.sum(); du = v-u; k0 = c[z0].copy()
        if how != 'own': c[told] = v.ravel()
        if how == 'shifted': c[z0] += du[:, 0]*X[:, 1]-du[:, 1]*X[:, 0]
        film.append([float(du[0, 0]*(X[0, 1]-X[1, 1])-du[0, 1]*(X[0, 0]-X[1, 0])), float(du[1, 0]*(X[0, 1]-X[1, 1])-du[1, 1]*(X[0, 0]-X[1, 0]))]); N = F.sums(*g, 4, c)[2]; S2.append((N-N.T)/2)
    a, b, _ = s.carry([g[1] for g in geo], S2, s.M0, M1, dt, x0[:, None], told[:0], np.zeros((0, 1))); return a[:, 0], b[:, 0], M1, film
adv = m.advance
for i in range(int(n)):
    keep = dict(m.__dict__); h = adv(dt); after = dict(m.__dict__)
    if h['step'] != dt: print('t %.4f halved: not read' % h['t'], flush=True); continue
    q1 = m.q.copy(); m.__dict__.update(keep); e = m.q[0, :2]-m.q[1, :2]; e = e/np.hypot(*e); g = float(st.gaps(F, m.q)[-1]); r = dict(t0=m.t, t1=h['t'], gap0=g, gap1=float(st.gaps(F, q1)[-1])); app = lambda x: float((x[told].reshape(-1, 3)[1, :2]-x[told].reshape(-1, 3)[0, :2])@e)*red; com = lambda x: ((mass[:, None]*x[told].reshape(-1, 3)[:, :2]).sum(0)).tolist(); en = lambda M, x: float(.5*x@(M@x)); solid = lambda x: float(.5*(mass[:, None]*x[told].reshape(-1, 3)[:, :2]**2).sum())
    r.update(before=dict(approach=app(m.x), common=com(m.x), energy=en(m.M0, m.x), solids=solid(m.x)), end=dict(approach=app(after['x']), common=com(after['x']), energy=h['energy']))
    for how in ('as is', 'shifted', 'own'): a, b, M1, film = stage1(m, dt, q1, how); r[how] = dict(approach=app(b), common=com(b), energy=en(M1, b), solids=solid(b), lost_by_step=en(m.M0, a-m.x)); r['false_flux'] = film
    rec.append(r); json.dump(rec, open(out, 'w')); print('t %.3f gap %.2e>%.2e approach %.2f > as is %.2f, shifted %.2f, own %.2f > end %.2f | energy %.2f > %.2f %.2f %.2f > %.2f | flux %s' % (h['t'], r['gap0'], r['gap1'], r['before']['approach'], *[r[k]['approach'] for k in ('as is', 'shifted', 'own')], r['end']['approach'], r['before']['energy'], *[r[k]['energy'] for k in ('as is', 'shifted', 'own')], r['end']['energy'], np.round(r['false_flux'], 4).tolist()), flush=True); m.__dict__.update(after)
