"""run.py: one scene file in, one json out.  python run.py SCENES.json NAME POINT STEP OUT.json [level=1] [grid=STEP] [steps=N]
POINT: REST, FLAGSHIP or HARD, the density the scene file gives under that name (a file of storing matter has it in the scene). grid: the smallest step the grids shall serve (this step, if not said)."""
import sys, json, time, resource, numpy as np
import scene as sc, form as fo, solve as so, step as st
def main(a):
    f, name, point, dt, out = a[:5]; o = dict(z.split('=') for z in a[5:]); odd = set(o)-{'level', 'grid', 'steps'}; dt = float(dt); log = []; np.set_printoptions(linewidth=250, precision=5)
    if odd: raise SystemExit('not known: %s' % odd)
    say = lambda z: (print(z, flush=True), log.append(z)); s = sc.Scene(f, name, point); w = time.time(); F = fo.Form(s.room, s.bodies, s.rho, s.mu, float(o.get('grid', dt)), float(o.get('level', 1)), s.mass); m = st.March(F, s, say); end = 'done'
    say('%s %s step %g: %d amounts, set up %.1f s; grids for steps from %g: first cells %s, factors %s' % (name, point, dt, F.n, time.time()-w, F.step, *(['%.3g' % getattr(b, k) for b in F.B[1:]] for k in ('first', 'growth'))))
    H = m.hist; plain = lambda v: np.asarray(v).tolist()
    def dump(): json.dump(dict(scene=name, point=point, step=dt, options=o, numbers=fo.NUM, amounts=F.n, end=end, log=log, t=[h['t'] for h in H], force=[plain(h['force']) for h in H], push=[plain(h['push']) for h in H], places=[plain(h['q'].ravel()) for h in H], speeds=[plain(h['v'].ravel()) for h in H], books=[{k: plain(v) for k, v in h.items() if k not in ('t', 'q', 'v', 'force', 'push')} for h in H], solves=so.Solver.count, sums=F.count, again=so.Solver.again), open(out, 'w'))
    try:
        for _ in range(int(o['steps']) if 'steps' in o else int(round(s.T/dt))): h = m.advance(dt); say('t %.4f force %s push %s v %s gap %.2e E %.6g loss %.4g work %.4g books %.1e left %.1e again %.1e last trial moved the push %.1e, flow %.1e trials %d %.1f s %.1f GB' % (h['t'], h['force'], h['push'], h['v'].ravel(), h['gap'], h['energy'], h['loss'], h['work'], h['book'], h['left'], h['again'], h['last'], h['change'], h['trials'], h['wall'], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)); dump()
    except fo.Stop as e: end = 'STOP at t %.4f: %s' % (m.t, e); say(end)
    dump()
if __name__ == '__main__': main(sys.argv[1:])
