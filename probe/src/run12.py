"""run12.py: one scene, one json in the race's own format (rows as the race's scorer reads them).
python run12.py SCENE POINT STEP OUT.json [who=rad|plain] [lie=0..5] [steps=N] [passes=2] [skew=1] [wrong=0] [endfix=1] [T=...]"""
import sys, json, time, resource, numpy as np
import lean, swap, march, form as fm, step as st, rad, rad4, film as fl, scene11 as sc, count, free12, soft12
LIE = [{}, dict(turn=.5), dict(turn=.25), dict(n=96), dict(sn=.5), dict(room=(.05, .11))]
L = lambda a: np.asarray(a, float).ravel().tolist()
def counting():
    """counts of the work by the race's prices: every visit of the sums, every solve"""
    F = fm.Form; m = F.mats
    def mats(s, p, V=None, c=None, only=None): count.visit('mass+loss' if c is None else 'mass+carrying', len(p['own']) if only is None else int((p['mat'][p['own']] == only).sum()), 2, c is not None); return m(s, p, V, c, only)
    F.mats = mats; P = st.pypardiso.PyPardisoSolver; old = P._call_pardiso
    def call(s, A, b):
        k = 'sym' if s.mtype == 2 else 'unsym'; ph = s.phase
        if ph in (11, 12, 13): s.iparm[17] = s.iparm[18] = -1
        r = old(s, A, b)
        if ph in (11, 12, 13): s._fill = int(s.iparm[17]); count.solved(k, A.shape[0], A.nnz, s._fill, 1e6*int(s.iparm[18]), 0., 0)
        if ph in (33, 13): n = 1 if np.ndim(b) == 1 else b.shape[1]; count.solved(k, A.shape[0], A.nnz, 0, 0., n*(4 if k == 'sym' else 2)*getattr(s, '_fill', 0), n, 0)
        return r
    P._call_pardiso = call
GRID = {}                                           # checks of the form: sides / small (sides of big / small round bodies), sfirst (first ring of the small), coat / scoat (width of the coat, big / small)
FIRST = [None]                                      # first ring of the big round bodies, if another than build 1's .05 is asked for (a check of the form, not of the step)
def bodies(d, rho, hard, lie, dens=None):
    H = .25; z = dict(LIE[lie]); z.update({'sn': FIRST[0]/.05} if FIRST[0] else {}); B = [fm.room(*d['room'], H/2, .6, H, 1., .5)]
    if 'room' in z:                                 # the room's even lines moved, walls and layers stay
        tb = fm.tb; keep = tb.lines; c = iter(z['room'])
        def lines(W, sw, g, h): x = keep(W, sw, g, h); k = np.flatnonzero(abs(np.diff(x)-np.diff(x).max()) < 1e-9); i = np.arange(k[0]+1, k[-1]+1); x = x.copy(); x[i] += next(c); return x
        tb.lines = lines; B = [fm.room(*d['room'], H/2, .6, H, 1., .5)]; tb.lines = keep
    for i, b in enumerate(d['bodies']):
        r = 0. if dens is None else dens[i]*rho
        if 'R' in b: big = b['R'] >= .2; B.append(fm.disc(b['R'], H, r, n=z.get('n') or GRID.get('sides' if big else 'small') or (64 if hard and big else None), s_n=(.05*z['sn'] if 'sn' in z else None) if big else GRID.get('sfirst'), L=GRID.get('coat' if big else 'scoat')))
        else: B.append(fm.straight(fm.box(*b['box']) if 'box' in b else b['poly'], H, r))
    return B
def main(a):
    name, pt, dt, out = a[:4]; cap = [float(z[4:]) for z in a[4:] if z.startswith('cap=')]; cap and resource.setrlimit(resource.RLIMIT_AS, (int(cap[0]*2**30),)*2); dt = float(dt); o = dict(z.split('=', 1) for z in a[4:]); who = o.get('who', 'rad'); lie = int(o.get('lie', 0)); passes = int(o.get('passes', 2)); FIRST[0] = float(o['first']) if 'first' in o else None; GRID.update({k: (int if k in ('sides', 'small') else float)(o[k]) for k in ('sides', 'small', 'sfirst', 'coat', 'scoat') if k in o}); lean.on(); swap.on([z for z in o.get('swap', '').split(',') if z]); log = []; say = lambda z: (print(z, flush=True), log.append(str(z))); counting(); SF = o.get('scenes', 'scenes')+'.json'; S = json.load(open(SF)); w0 = time.time()
    R = dict(race=11, who=who, build=1, scene=name, point=pt, step=dt, lie=lie, options=o, end='running', log=log, rows=[], work=[])
    def dump(): R['sec'] = time.time()-w0; R['gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20; json.dump(R, open(out, 'w'))
    last = dict(E=0., W=0., t=time.time(), i=0)
    def row(t, h, force, push, q, v, b, gap=9., trials=1, **k):
        """one accepted step"""
        r = dict(t=float(t), h=float(h), force=L(force), push=L(push), own_push=L(push), places=L(q), speeds=L(v), energy=float(b['E']), weak=float(b['E_weak']), loss=float(b['loss']), weak_loss=float(b['loss_weak']), work=float(b['work']), book=float(b['shut'])*max(float(b['E'])+float(b['E_weak']), abs(float(b['work']))), gap=float(gap), trials=int(trials), **k); r['rise'] = r['energy']-last['E']+r['loss']-r['work']; r['rise_w'] = r['rise']+r['weak']-last['W']+r['weak_loss']; last.update(E=r['energy'], W=r['weak']); R['rows'].append(r); turn = max(r['loss'], abs(r['work']), 1e-300)
        if r['rise_w'] > 1e-6*turn: say('RISE %.1e of the turnover at t %.4f' % (r['rise_w']/turn, t))
        print('t %.4f F %s P %s v %s E %.6g rise %.1e shut %.0e left %.0e trials %d gap %.4g' % (t, np.round(r['force'], 3).tolist(), np.round(r['push'], 3).tolist(), np.round(r['speeds'], 4).tolist(), r['energy'], r['rise_w']/turn, b['shut'], rad.Lu.worst, trials, gap), flush=True)
    def done(t):
        c = count.take(); now = time.time(); R['work'].append(dict(c, t=t, sec=round(now-last['t'], 2), did=len(R['rows'])-last['i'])); last.update(t=now, i=len(R['rows'])); print('   %.1f s, work %.3e' % (R['work'][-1]['sec'], c['work']), flush=True); dump()
    try:
        if name not in S: R['kind'] = 'soft'; soft12.run(name, pt, dt, o, who, passes, row, done, say, R, last)
        else:
            d = sc.load(name, SF); rho = d['rho'][pt]; hard = pt == 'HARD'; q0 = np.array(d['q0'], float); nb = len(q0)
            if 'turn' in LIE[lie]: n = 64 if hard else 32; q0[0, 2] += LIE[lie]['turn']*2*np.pi/n
            if d['move']['kind'] == 'free': R['kind'] = 'free'; free12.run(d, rho, dt, q0, bodies(d, rho, hard, lie, d['move']['density_ratio']), o, who, passes, row, done, say)
            else:
                R['kind'] = 'jump' if d.get('jump') else 'told'; F = fm.Form(bodies(d, rho, hard, lie), d['mu'], rho, 2.5e-6); K = rad.Rad if who == 'rad' else st.Sim; qk = dict(q=int(o['q'])) if 'q' in o else {}; K = rad4.Rad4 if qk else K; m = K(F, q0, [True]*nb, passes, bool(int(o.get('skew', 1))), **qk); P, V = sc.pose(dict(d, q0=q0)), sc.rate(d); R['amounts'] = int(F.n)
                if who == 'rad': m.law = fl.Films(d['bodies'], d['room'], d['mu']); m.endfix = bool(int(o.get('endfix', 1))); m.wrong = bool(int(o.get('wrong', 0)))
                n = int(o.get('steps', 0)) or int(round(float(o.get('T', d['T']))/dt)); R['steps'] = n; say('%s %s %s step %g lie %d: %d amounts' % (who, name, pt, dt, lie, F.n))
                for i in range(n):
                    t0, t1 = i*dt, (i+1)*dt
                    if who == 'rad': p, b = m.told_step(dt, P(t1), V(t1)); f = m.end_force
                    else: f, b = m.step(dt, P(t1), V(t1), lambda s: (P(t0+s*dt).ravel(), V(t0+s*dt).ravel())); p = f
                    m.accept(); row(t1, dt, f, p, P(t1), V(t1), b); done(t1)
                    if i == n-1: count.visit('check', 1, 0); R['alarm'] = m.alarm() if who == 'plain' else None
        R['end'] = 'done'
    except (SystemExit, st.Unsettled) as e: R['end'] = 'STOP: %s' % e; done(last['t'])
    say(R['end']); dump()
if __name__ == '__main__': main(sys.argv[1:])
