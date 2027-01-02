"""march.py: one scene in, one json out.  python march.py SCENE.json[:name] --point FLAGSHIP --dt .05 --H .25 --rule plain|two --passes 2 --out out.json"""
import json, time, argparse, numpy as np
import form as fm, step as st, skin as sk, table as tb
def ramp(t, tr=.25): z = min(max(t/tr, 0.), 1.); return (tr*(z**3-z**4/2) if t < tr else tr/2+t-tr), z*z*(3-2*z)
def skin(b):
    if 'R' in b: return sk.disc(b['R'])
    if 'box' in b: return sk.poly(fm.box(*b['box']))
    if b.get('shape') == 'half': r = b['r']; c = b.get('about', 4*r/(3*np.pi)); return sk.Skin([(r, -c, -r, -c, np.pi/2), (-r, -c, r, -c, 0.)])       # flat side down, about its centre of mass
    if 'pieces' in b: return sk.Skin(b['pieces'])
    return sk.poly(b['poly'])
def build(d, H, rho, dt, eps=2.5e-6, dens=None, wall=None, say=True, coarse=1.):
    """grids by LAW.md, laid for steps of dt; H .125: every count doubled, first cell halved"""
    fine = int(round(.25/H)); B = [fm.room(*d['room'], wall or H, .6, H, 1., .5)]
    for i, b in enumerate(d['bodies']):
        k = skin(b); s = (sk.first_cell(k.width, d['mu'], rho, dt) if rho else k.width/100)/fine; B.append(fm.body(k, s, rho=0. if dens is None else dens[i]*rho, fine=fine))
        if say: print('grid of body %d, laid for a step of %g:' % (i+1, dt), B[-1].G.said, flush=True)
    return fm.Form(B, d['mu'], rho, eps*(H/.25))
def RULE(F, n):                                     # finer sums for checks: n x n points a triangle and a strip, kept through the alarm
    if n: f = F.rule; F.rule = lambda r=None: f((tb.product(n), n) if r is None else r); F.rule()
def look(o, S, at): o.setdefault('flow', []).append(S.flow(at).tolist()) if at is not None else None        # speeds of the flow at given points, at the step's end
def points(f): return None if f is None else np.array(json.load(open(f)), float)
def told(d, rho, dt, H, rule='plain', passes=2, T=None, lay=None, wall=None, skew=True, eps=2.5e-6, at=None, follow=None, count=False, theta=1., points=None, limit=None, resume=None, state=None):
    F = build(d, H, rho, lay or dt, eps, wall=wall); F.theta = theta; RULE(F, points); q0, V = np.array(d['q0'], float), np.array(d['move']['V'], float); pose = lambda t: q0+ramp(t)[0]*V; rate = lambda t: ramp(t)[1]*V; S = st.Sim(F, q0, [True]*len(q0), passes, skew); S.follow = follow; n = int(round((T or d['T'])/dt)); o = dict(n=F.n, grid=[b.G.said for b in F.b[1:]], lay=lay or dt, corners=[len(b.G.X) for b in F.b], t=[], F=[], book=[], sec=[], alarm=[])
    k0 = 0; born = time.time()
    if resume: z = np.load(resume, allow_pickle=True); S.x, S.p, S.old, S.k = z['x'], z['x'], z['x'], int(z['k']); k0 = S.k; o.update(json.loads(str(z['o']))); S.end = S.places(pose(k0*dt).ravel())          # go on between two steps
    for k in range(k0, n):
        if limit and time.time()-born > 60*limit: np.savez_compressed(state, x=S.x, k=S.k, o=json.dumps(o)); print('LIMIT: stopped before step %d, state kept' % k, flush=True); return o, S
        t0 = k*dt; w = time.time(); f, b = S.step(dt, pose(t0+dt), rate(t0+dt), lambda s: (pose(t0+s*dt).ravel(), rate(t0+s*dt).ravel()), two=rule == 'two'); S.accept(); o['t'].append(t0+dt); o['F'].append(f.ravel().tolist()); o['book'].append(b); o['sec'].append(time.time()-w); look(o, S, at)
        print('t %.4f F %s E %.6g false %.2e shut %.1e %.1fs' % (t0+dt, np.array2string(f.ravel(), precision=5, max_line_width=250), b['E'], b['false'], b.get('shut', 0), o['sec'][-1]), flush=True)
        if k in (0, n//2, n-1): a = S.alarm(); o['alarm'].append(S.alarms); print('alarm parts: loss %.1e mass %.1e carrying %.1e' % tuple(S.alarms)); print('  where the carrying differs:', S.where); print('ALARM: the loss summed again differs by %.3g %%' % (100*a) if abs(a) > 1e-3 else 'loss summed again: %.2g' % a, flush=True)
    o['solve'] = dict(worst=st.Direct.worst, again=st.Direct.again); print('carrying solves:', o['solve'], flush=True); o['cg'] = S.counts() if count else {}; return o, S
def main():
    a = argparse.ArgumentParser(); a.add_argument('scene'); a.add_argument('--point', default='FLAGSHIP'); a.add_argument('--dt', type=float, default=.05); a.add_argument('--H', type=float, default=.25); a.add_argument('--rule', default='plain'); a.add_argument('--passes', type=int, default=2); a.add_argument('--T', type=float); a.add_argument('--out', default='out.json'); a.add_argument('--noskew', action='store_true'); a.add_argument('--eps', type=float, default=2.5e-6); a.add_argument('--at'); a.add_argument('--follow', action='store_true'); a.add_argument('--lay', type=float); a.add_argument('--theta', type=float, default=1.); a.add_argument('--points', type=int); a.add_argument('--plant', action='store_true'); a.add_argument('--grade', action='store_true'); a.add_argument('--plain', action='store_true'); a.add_argument('--limit', type=float); a.add_argument('--resume'); a.add_argument('--count', action='store_true'); a.add_argument('--wall', type=float); z = a.parse_args(); sk.Skin.more = 0. if z.plant else 1.; sk.GRADE[0] = z.grade; sk.PLAIN[0] = z.plain
    f, _, n = z.scene.partition(':'); d = json.load(open(f)); d = d[n] if n else d; rho = d['rho'][z.point] if isinstance(d['rho'], dict) else d['rho']
    o, S = told(d, rho, z.dt, z.H, z.rule, z.passes, z.T, z.lay, z.wall, skew=not z.noskew, eps=z.eps, at=points(z.at), follow=True if z.follow else None, count=z.count, theta=z.theta, points=z.points, limit=z.limit, resume=z.resume, state=z.out[:-5]+'.npz'); o.update(scene=n or f, point=z.point, dt=z.dt, H=z.H, rule=z.rule, passes=z.passes); json.dump(o, open(z.out, 'w'))
if __name__ == '__main__': main()
