"""run.py: one scene file in, one json out.  python run.py SCENES.json NAME POINT STEP OUT.json [level=1 two=0 second=1 passes=1 steps=0 alarm=1 ...]"""
import sys, os, json, time, numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D]
import scene10 as sc, form as fo, step as st
KEYS = dict(H=float, sw=float, sc=float, n=int, ns=int, sn=float, L=float, B=float, g=float, smax=float, L0=float, eps=float, theta=float, degree=int, second=int)
def main(a):
    f, name, pt, dt, out = a[:5]; o = dict(z.split('=') for z in a[5:])
    if 'scenes' in json.load(open(f)): import soft; return soft.main([f, name, dt, out]+a[5:])                # the soft sheet's file: its scenes carry their point in the name
    lev = float(o.get('level', 1)); d = sc.load(name, f); rho = dict(d['rho'], REST=0.)[pt]; dt = float(dt); fkw = {k: KEYS[k](o[k]) for k in KEYS if k in o}; free = d['move']['kind'] == 'free'; log = []; say = lambda z: (print(z, flush=True), log.append(z))
    if pt == 'HARD': fkw.setdefault('n', 64)
    for b, z in enumerate(map(float, o['turn'].split(','))) if 'turn' in o else (): d['q0'][b][2] += z*2*np.pi/fkw.get('n', 32)            # the lie of round bodies' grids, in sides
    np.set_printoptions(linewidth=250); t0 = time.time(); F = fo.Form(d['room'], d['bodies'], rho, d['mu'], level=lev, mass=sc.mass(d, rho) if free else None, **fkw); kw = dict(passes=int(o.get('passes', 1)), two=bool(int(o.get('two', 0))), end=bool(int(o.get('end', 0))), alarm=bool(int(o.get('alarm', 1))), skew=bool(int(o.get('skew', 1))), tie=bool(int(o.get('tie', 1))), follow=bool(int(o.get('follow', 0))), points=json.load(open(o['points'])) if 'points' in o else d.get('points'), rule=o.get('rule', 'page'), way=int(o.get('way', 0)), con=int(o.get('con', 0)), tol=float(o.get('tol', 1e-5)), gtol=float(o.get('gtol', 1e-3)), curve=int(o.get('curve', o.get('rule', 'page') == 'page')), log=say)
    tl = d['move'].get('told', [False]*len(d['bodies'])); P0 = R0 = None; pm = sc.push_mean(d, rho) if free else None
    if d['move'].get('steady'): z = np.array(d['move']['push_per_density'], float)*rho; pm = lambda a, b: z
    if any(tl):                                     # told bodies beside free ones: a smooth start, even speed, a smooth stop
        V, q0, (ta, tb) = np.array(d['move']['V'], float), np.array(d['q0'], float), d['move']['brake']; way = lambda t: sc.ramp(t)[0]-(tb-ta)*((lambda z: z**3-z**4/2)(min(max((t-ta)/(tb-ta), 0), 1.)))-max(t-tb, 0.); spd = lambda t: sc.ramp(t)[1]-(lambda z: z*z*(3-2*z))(min(max((t-ta)/(tb-ta), 0), 1.)); P0, R0 = (lambda t: q0+way(t)*V), (lambda t: spd(t)*V)
    m = st.March(F, d['q0'], P0, R0, push_mean=pm, free=[b for b in range(len(d['bodies'])) if not tl[b]], **kw) if free else st.March(F, d['q0'], sc.pose(d), sc.rate(d), **kw); ('V0' in d and m.start(d['V0'])); n = int(o.get('steps', 0)) or int(round(d['T']/dt)); end = 'done'
    say('%s %s step %g: %d amounts %s, set up %.1f s' % (name, pt, dt, F.n, [G.n for G in F.G], time.time()-t0)); dump = lambda: json.dump(dict(scene=name, point=pt, step=dt, options=o, eps=F.eps, numbers=F.N, second=F.second, passes=m.passes, amounts=F.n, corners=[len(G.X) for G in F.G], end=end, log=log, t=[h['t'] for h in m.hist], force=[h['force'].tolist() for h in m.hist], places=[h['q'].ravel().tolist() for h in m.hist], speeds=[h['v'].ravel().tolist() for h in m.hist], books=[{k: (float(v) if np.ndim(v) == 0 else v) for k, v in h.items() if k not in ('t', 'q', 'v', 'force')} for h in m.hist]), open(out, 'w'))
    try:
        for i in range(n):
            h = m.advance(dt)
            say('t %.4f force %s v %s gap %.2e E %.6g weak %.1e loss %.4g work %.4g books %.1e %.1e alarm %.1e trials %d  %.1f s' % (h['t'], np.array2string(h['force'], precision=5), np.array2string(h['v'].ravel(), precision=5), h['gap'], h['energy'], h['weak'], h['loss'], h['work'], h['book1'], h['book2'], h.get('alarm', 0), h['trials'], h['wall'])); dump()
    except st.Stop as e: end = 'STOP at t %.4f: %s' % (m.t, e); say(end)
    dump()
    try:
        import score10; t = [h['t'] for h in m.hist]; print(json.dumps(score10.free(name, pt, t, [h['q'].ravel() for h in m.hist], [h['v'].ravel() for h in m.hist]) if free else score10.told(name, pt, t, [h['force'] for h in m.hist])))
    except Exception as e: print('no reference:', repr(e)[:200])
if __name__ == '__main__': main(sys.argv[1:])
