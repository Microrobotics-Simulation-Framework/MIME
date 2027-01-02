"""run11.py (R11RAC): the race's one driver. Every entrant runs THIS file with its own step.
python run11.py SCENE POINT STEP OUT.json [lie=0..5] [who=plain] [prog=step] [soft=soft] [limit=55] [resume=OUT.state] [steps=N] [alarm=0] [any other option=number goes to the entrant's March / Soft]
SCENE: a name in scenes.json, or a soft one in soft_scenes.json. prog, soft: the modules that hold the entrant's `March` and `Soft`."""
import sys, os, json, time, pickle, resource, importlib, numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D]
import scene11 as sc, grid as gr, form as fo, step as st, count, outline, films
outline.table, outline.swing = films.table, films.swing                # R11TIE: RAD's closed film law (its outline.py, here films.py) under the name its rad.py asks for; the skin rule's outline.py has no such names
LIE = [{}, dict(turn=(.5, 0)), dict(turn=(.25, 0)), dict(n=96), dict(sn=.0075), dict(room=(.05, .11))]
GRID = dict(H=float, sw=float, sc=float, n=int, ns=int, sn=float, L=float, B=float, g=float, smax=float, L0=float, eps=float, theta=float, degree=int, second=int, law=float, lay=int, side=int, nr=int, cols=int, s1=float, fs=float, ma=float, nsmall=int, nbig=int, lat=eval, dep=eval, rx=eval, ry=eval, plain=int, fan=int, chess=int, na=int, Bc=float, pm=int, ra=float, rb=float)
def shifted(a, b):
    """the room's inner lines moved by a, b (lengths); walls, bodies and all other grids stay: the same scene on another lie of the room's grid"""
    def room(W, Hh, H, sw, g):
        def line(A, p): e = gr.layers(sw, g, 9e9, A/2, H); m = A-2*e[-1]; n = max(int(round(m/H)), 1); i = np.arange(n+1)/n*m; i[1:-1] += p; return np.concatenate([e[:-1], e[-1]+i[:-1], (A-e)[::-1]])
        x, y = line(W, a), line(Hh, b); X = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2); return gr.Grid(X, gr.lattice(len(x)-1, len(y)-1))
    return room
def num(z):
    try: return json.loads(z)
    except ValueError: return z
L = lambda a: np.asarray(a, float).ravel().tolist()
def main(a):
    name, pt, dt, out = a[:4]; dt = float(dt); o = dict(z.split('=', 1) for z in a[4:]); o0 = dict(o); pop = lambda k, v: type(v)(num(o.pop(k))) if k in o else v
    lie = pop('lie', 0); who = o.pop('who', 'plain'); ps = o.pop('prog', 'step'); pso = o.pop('soft', 'soft'); limit = pop('limit', 1e9)*60; res = o.pop('resume', None); steps = pop('steps', 0); lev = pop('level', 1.); stf = pop('scenes', 'scenes.json'); stf = os.path.join(D, stf)
    import cells                                                   # R11SQ2: cells=G5 [half=2] [hr=.25] [thin=0] : the cells used in space; any key of them may be given by itself
    if 'cells' in o or 'hr' in o:
        c = o.pop('cells', None); hh = pop('half', 1); Z = cells.G[c] if c else {}; hr = pop('hr', Z.get('hr', .5)); th = pop('thin', 1); RW, RH = json.load(open(stf))[name]['room']
        if c: o.setdefault('lat', str(list(map(float, cells.halve([0.]+Z['lat']+[1.], hh)[1:-1])))); o.setdefault('dep', str(list(map(float, cells.halve([0.]+Z['dep'], hh)[1:]))))
        o['rx'] = str(cells.lines(RW, hr/hh).tolist()); o['ry'] = str(cells.lines(RH, hr/hh, cells.halve(cells.THIN, hh) if th else ()).tolist())
    grid = {k: GRID[k](o.pop(k)) for k in list(o) if k in GRID}; own = {k: num(v) for k, v in o.items()}; own.setdefault('alarm', 0); log = []; say = lambda z: (print(z, flush=True), log.append(str(z))); w0 = time.time(); S = json.load(open(stf)); soft = name not in S
    PM = importlib.import_module(ps); SM = importlib.import_module(pso) if soft else None; count.install(fo, PM if hasattr(PM, 'PyPardisoSolver') else st, SM); z = LIE[lie]
    if soft: k = 'soft'; d, m, F, hist, adv = open_soft(name, lev, SM, own, say)
    else:
        d = sc.load(name, stf); rho = d['rho'][pt]; free = d['move']['kind'] == 'free'; k = 'free' if free else 'jump' if d.get('jump') else 'told'
        if pt == 'HARD' and 'law' not in grid: grid.setdefault('n', 64)
        grid.update({q: z[q] for q in ('n', 'sn') if q in z}); gr.room = shifted(*z['room']) if 'room' in z else gr.room
        for b, q in enumerate(z.get('turn', ())): d['q0'][b][2] += q*2*np.pi/grid.get('nr' if 'law' in grid else 'n', 32)
        F = fo.Form(d['room'], d['bodies'], rho, d['mu'], level=lev, mass=sc.mass(d, rho) if free else None, **grid); F.circ = [0.]+[b.get('R', 0.) for b in d['bodies']]; kw = dict(log=say, **{k2: (bool(v) if k2 in ('two', 'end', 'alarm', 'skew', 'tie', 'follow') else v) for k2, v in own.items()})
        m = PM.March(F, d['q0'], push_mean=sc.push_mean(d, rho), free=range(len(d['bodies'])), **kw) if free else PM.March(F, d['q0'], sc.pose(d), sc.rate(d), **kw); hist = m.hist; adv = m.advance
    n = steps or int(round(d['T']/dt)); R = dict(race=11, who=who, scene=name, point=pt, step=dt, lie=lie, kind=k, options=o0, amounts=int(F.n), steps=n, end='running', log=log, rows=[], work=[]); i0 = 0; seen = 0
    if res: q = pickle.load(open(res, 'rb')); [setattr(m, a_, v) for a_, v in q['m'].items()]; [setattr(m.m, a_, v) for a_, v in q['mm'].items()]; R['rows'], R['work'], i0 = q['rows'], q['work'], q['i']; log.extend(q['log']+['RESUMED at step %d' % i0]); m.M0 = m.mats(m.P if soft else m.q, None, 1)[1]; hasattr(m, 'S') and isinstance(m.S, dict) and m.S.get('M') is None and m.S.update(M=m.M0); m.hist = []; hist = m.hist; count.take()
    def dump(): json.dump(R, open(out, 'w'))
    say('%s %s %s step %g lie %d: %d amounts, set up %.1f s' % (who, name, pt, dt, lie, F.n, time.time()-w0)); count.take()
    try:
        for i in range(i0, n):
            w = time.time(); adv(dt); c = count.take(); [say('t %.4f %s' % ((i+1)*dt, z_)) for z_ in c['loud']]; R['work'].append(dict(c, t=(i+1)*dt, sec=round(time.time()-w, 2), did=len(m.hist)-seen)); new = m.hist[seen:]; seen = len(m.hist); E0, W0 = (R['rows'][-1]['energy'], R['rows'][-1]['weak']) if R['rows'] else (m.m.energy(m.start) if soft else 0., 0.)
            for h in new: r = soft_row(h, m, F) if soft else row(h); r['rise'] = r['energy']-E0+r['loss']-r['work']; r['rise_w'] = r['rise']+r['weak']-W0+r['weak_loss']; E0, W0 = r['energy'], r['weak']; R['rows'].append(r); print('t %.4f F %s P %s v %s E %.6g rise %.1e book %.1e' % (r['t'], np.round(r['force'], 3).tolist(), np.round(r['push'], 3).tolist(), np.round(r['speeds'], 4).tolist(), r['energy'], r['rise_w'], r['book']), flush=True)
            print('   work %.3e (sums %.3e, solves %.3e), leftovers %s, %.1f s' % (c['work'], c['ops_sums'], c['ops_solves'], ' '.join('%s %.0e' % (k_, v_[2]) for k_, v_ in c['left'].items()), time.time()-w), flush=True); R['sec'] = time.time()-w0; R['gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20; dump()
            if not np.isfinite(R['rows'][-1]['energy']): raise st.Stop('energy not finite')
            if time.time()-w0 > limit and i+1 < n: keep(m, R, i+1, out); R['end'] = 'LIMIT: resume from step %d' % (i+1); break
        else: R['end'] = 'done'
    except (st.Stop, getattr(PM, 'Stop', st.Stop)) as e: R['end'] = 'STOP at t %.4f: %s' % (m.t, e); R['work'].append(dict(count.take(), t=float(m.t), sec=0., did=0))
    say(R['end']); dump()
def row(h):
    """one accepted step of a rigid scene"""
    g = lambda k, v=0.: float(h.get(k, v)); E = h['force']; return dict(t=float(h['t']), h=float(h['step']), force=L(E), push=L(h.get('push', E)), own_push=L(h.get('own_push', h.get('push', E))), places=L(h['q']), speeds=L(h['v']), energy=g('energy'), weak=g('weak'), loss=g('loss'), weak_loss=g('weak_loss'), work=g('work'), book=abs(g('book1'))+abs(g('book2')), gap=g('gap', 9.), trials=int(h.get('trials', 1)), change=list(h.get('change', [])), said=h.get('said'))
def keep(m, R, i, out):
    def ok(v):
        try: pickle.dumps(v); return not hasattr(v, 'nnz')
        except Exception: return False
    skip = ('F', 'm', 'hist', 'M0', 'k0', 'log', 'pose', 'rate', 'push', 'lap'); q = dict(m={k: v for k, v in vars(m).items() if k not in skip and ok(v)}, mm={'X': m.m.X} if hasattr(m, 'm') else {}, rows=R['rows'], work=R['work'], log=R['log'], i=i); pickle.dump(q, open(out.replace('.json', '')+'.state', 'wb'))
def open_soft(name, lev, SM, own, say):
    """the frozen soft program's own reading of a soft scene, without its loop"""
    J = json.load(open(os.path.join(D, 'soft_scenes.json'))); d = J['scenes'][name]; r = d['rest']; G = float(d['G']); dr = d.get('drive', {}); word = [dr.get(k, 'free') for k in ('x', 'y', 'turn')]; n1 = lambda w: 1. if w.split()[1] == 'r(t)' else float(w.split()[1].replace('*r(t)', '')); told = [(n1(w),) if w.startswith('told') else None for w in word]; given = [n1(w) if w.startswith('given') else None for w in word]; push = None; ow = {k: v for k, v in own.items() if k != 'alarm'}
    if 'push_per_area' in d:
        amp = 2500. if '2500*' in d['push_per_area'] else 250.
        def push(t, m, X):
            g = np.sin(np.pi*t/.6)**2 if t < .6 else 0.; f = np.zeros((m.N, 2)); V = m.rest[m.T]; A = abs((V[:, 1, 0]-V[:, 0, 0])*(V[:, 2, 1]-V[:, 0, 1])-(V[:, 1, 1]-V[:, 0, 1])*(V[:, 2, 0]-V[:, 0, 0]))/2
            for k in (3, 4, 5): Y = m.rest[m.T[:, k]]; np.add.at(f, m.T[:, k], (A/3)[:, None]*amp*g*(np.array([1, .3])+Y@np.array([[0, .5], [.5, 0]])))
            return f.ravel()
    F = fo.Form(J['common']['room'], [dict(box=[r['w'], r['h']], G=G, rho=float(d['density']))], d['density'], level=lev); s = SM.Soft(F, np.array(d['middle'], float), G, d.get('stretch_at_start', np.eye(2)), told, given, push, d.get('turned', 0.), log=say, **ow); s.start = s.m.X.copy(); s._mean = np.zeros(3); s._t = 0.; Halt = getattr(SM.st, 'NotSettled', st.NotSettled)
    def adv(dt, deep=0):
        try: s.advance(dt)
        except Halt as e:
            if deep == 3: raise
            say('HALVED at t %.4f, step %g: %s' % (s.t, dt, e)); adv(dt/2, deep+1); adv(dt/2, deep+1)
    return d, s, F, s.hist, adv
def soft_row(h, s, F):
    """push = body on water, mean over the step = drive - (mass x change of mean speed) / step; drive: the mean of ALL pushes the program put on the body in the step (h['drive']; else told pushes + the given one at the frozen program's two moments)"""
    dt = h['t']-s._t; T = s._t; m = s.m; X = m.X; C = X[m.T]; mid = np.asarray(h['mid']); A = abs((C[:, 1, 0]-C[:, 0, 0])*(C[:, 2, 1]-C[:, 0, 1])-(C[:, 1, 1]-C[:, 0, 1])*(C[:, 2, 0]-C[:, 0, 0]))/2; I = F.rh[1]*sum((A/3*((C[:, k]-mid)**2).sum(1)).sum() for k in (3, 4, 5)); M = np.array([s.mass, s.mass, I]); v = np.asarray(h['mean'], float)
    if 'drive' in h: dr = np.asarray(h['drive'], float)
    else:
        dr = np.array(h['push'], float)
        if s.push: 
            for w, t in ((.75, T+.375*dt), (.25, T+dt)): f = s.push(t, m, X).reshape(-1, 2); dr = dr+w*np.array([*f.sum(0), ((X-mid)[:, 0]*f[:, 1]-(X-mid)[:, 1]*f[:, 0]).sum()])
    P = dr-M*(v-s._mean)/dt; s._mean = v; s._t = h['t']; E = float(h['energy'])+float(h['stored'])
    return dict(t=float(h['t']), h=float(dt), force=L(h.get('end_force', P)), push=L(P), drive=L(dr), places=L([*mid, 0.]), speeds=L(v), energy=E, stored=float(h['stored']), weak=float(h.get('weak', 0.)), loss=float(h['loss']), weak_loss=float(h.get('weak_loss', 0.)), work=float(h['work']), book=abs(float(h['book1']))+abs(float(h['book2'])), gap=9., trials=int(h['repeats']), det=L(h['det']))
if __name__ == '__main__': main(sys.argv[1:])
