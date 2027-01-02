"""run.py: one scene file in, one json out.  python run.py SCENES.json NAME POINT STEP OUT.json [level=1] [grid=STEP] [steps=N]
POINT: REST, FLAGSHIP or HARD, the density the scene file gives under that name (a file of storing matter has it in the scene). grid: the smallest step the grids shall serve (this step, if not said). level: every size coarser by it.
The file is written after every step. Its `end` says done, or why the run stopped; `log` holds everything said aloud. An end force that isn't meant is NaN."""
import pickle, sys, json, time, resource, numpy as np
import scene as sc, form as fo, solve as so, step as st, places as pl
plain = lambda v: np.asarray(v).tolist()
LINE = 't %.4f force %s push %s v %s gap %.2e E %.6g loss %.4g work %.4g books %.1e left %.1e again %.1e last trial moved the push %.1e, flow %.1e trials %d %.1f s %.1f GB'
KEPT = ('t', 'q', 'x', 'line', 'rate', 'slope', 'X', 'turn', 'top', 'hist')
def again(m, f):
    """goes on from a state file: what the march has kept; its matrices at the place are made anew"""
    z = pickle.load(open(f, 'rb')); [setattr(m, k, z[k]) for k in KEPT]; m.told_before = z['log']
    for i, a in m.m.items(): a.P = z['P'][i]; a.X = z['X'][i]
    m.P = dict(z['P']); o = m.look(m.q, {b: (P, 0*P) for b, P in m.P.items()}, None, 3); m.M0 = o[1]; m.R0 = m.own(o[2])
def main(a):
    f, name, point, dt, out = a[:5]; o = dict(z.split('=') for z in a[5:]); dt = float(dt); fo.NUM.update({k[4:]: float(o.pop(k)) for k in list(o) if k[:4] == 'num.'}); odd = set(o)-{'level', 'grid', 'steps', 'places', 'cut', 'mean', 'sides', 'plant', 'limit', 'resume', 'flow'}
    if odd: raise SystemExit('not known: %s' % odd)
    st.places(int(o.get('places', 2)), 'plant' in o); st.TIMES = float(o.get('cut', 4)) or np.inf; st.MEAN = o.get('mean', '1') == '1'; st.FLOW = float(o.get('flow', st.FLOW)); fo.NUM['turnbig'] = int(o.get('sides', fo.NUM['turn'])); end = st.END = time.time()+60*float(o.get('limit', 50))
    np.set_printoptions(linewidth=250, precision=5); start = time.time(); log = []; H = []
    def say(z): print(z, flush=True); log.append(z)
    d = dict(scene=name, point=point, step=dt, options=o, numbers=dict(fo.NUM, FLOW=st.FLOW, STILL=st.STILL, MOST=st.MOST, TIMES=st.TIMES, DEEP=st.DEEP, BAD=st.BAD, SMALL=pl.SMALL, LINE=so.LINE), amounts=0, end='running', log=log)
    def dump():
        d.update(t=[h['t'] for h in H], solves=so.Solver.count, again=so.Solver.again, sums={str(k): int(v) for k, v in F.count.items()}, seconds=time.time()-start); own = {'force': 'force', 'push': 'push', 'places': 'q', 'speeds': 'v'}
        for k, h_ in own.items(): d[k] = [plain(h[h_] if h[h_].ndim == 2 and k in ('force', 'push') else h[h_].ravel()) for h in H]
        d['books'] = [{k: plain(v) for k, v in h.items() if k not in ('t', *own.values())} for h in H]; json.dump(d, open(out, 'w'))
    try:
        s = sc.Scene(f, name, point); F = fo.Form(s.room, s.bodies, s.rho, s.mu, float(o.get('grid', dt)), float(o.get('level', 1)), s.mass); m = st.March(F, s, say); H = m.hist; d['amounts'] = F.n
        say('%s %s step %g: %d amounts, set up %.1f s; grids for steps from %g: first cells %s, factors %s' % (name, point, dt, F.n, time.time()-start, F.step, *(['%.3g' % getattr(b, k) for b in F.B[1:]] for k in ('first', 'growth'))))
        if 'resume' in o: again(m, o['resume']); log[:0] = m.told_before; H = m.hist
        keep = lambda m: pickle.dump(dict({k: getattr(m, k) for k in KEPT}, P={i: a.P for i, a in m.m.items()}, log=log), open(out[:-5]+'.state', 'wb'))
        for _ in range(round(m.t/dt), int(o.get('steps', round(s.T/dt)))):
            if time.time() > end: raise fo.Stop('time is up')
            h = m.advance(dt); dump(); keep(m)
            say(LINE % (h['t'], h['force'], h['push'], h['v'].ravel(), h['gap'], h['energy'], h['loss'], h['work'], h['book'], h['left'], h['again'], h['last'], h['change'], h['trials'], h['wall'], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20))
        d['end'] = 'done'
    except Exception as e: d['end'] = '%s at t %.4f: %s' % ('STOP' if isinstance(e, fo.Stop) else 'ERROR '+type(e).__name__, H[-1]['t'] if H else 0., e); say(d['end'])
    dump()
if __name__ == '__main__': main(sys.argv[1:])
