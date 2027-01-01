"""run.py SCENE POINT tag=NAME dt=.05 [T= turn=a,b room=p,q n= ns= sn= level= mean=1 ahead=1 told=mean wind=rub jump=t,v0,v1 ...]: one scene -> out/NAME.json
turn: the lie of round bodies' grids, in sides; room: the room's inner lines moved by p, q of a cell; jump=t,a,b: a disc's told speed a before t and b from t on (ramp to a first if a > 0)"""
import sys, os, json, time, resource, numpy as np, scene10 as sc, grid as gr, form as fo, step as st, new
def main(a):
    o = dict(z.split('=', 1) for z in a[2:]); tag = o.pop('tag'); d = sc.load(a[0]); rho = d['rho'][a[1]]; dt = eval(o.pop('dt', '.05')); kw = dict(mean=int(o.pop('mean', 1)), ahead=int(o.pop('ahead', 1)), told=o.pop('told', 'mean'), wind=o.pop('wind', 'rub')); [kw.__setitem__(k, float(o.pop(k))) for k in ('tol', 'gtol') if k in o]
    T = float(o.pop('T', d['T'])); turn = [float(z) for z in o.pop('turn', '0').split(',')]; sh = [float(z) for z in o.pop('room', '0,0').split(',')]; jump = [float(z) for z in o.pop('jump').split(',')] if 'jump' in o else None; f = dict(level=float(o.pop('level', 1)), **{k: float(v) for k, v in o.items()}); free = d['move']['kind'] == 'free'
    if a[1] == 'HARD': f.setdefault('n', 64)
    for b, z in enumerate(turn): d['q0'][b][2] += z*2*np.pi/f.get('n', 32)
    def room(W, Hh, H, sw, g):
        def line(A, p): e = gr.layers(sw, g, 9e9, A/2, H); m = A-2*e[-1]; n = max(int(round(m/H)), 1); i = np.arange(n+1)/n*m; i[1:-1] += p*m/n; return np.concatenate([e[:-1], e[-1]+i[:-1], (A-e)[::-1]])
        x, y = line(W, sh[0]), line(Hh, sh[1]); X = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2); return gr.Grid(X, gr.lattice(len(x)-1, len(y)-1))
    gr.room = room if any(sh) else gr.room; log = []; say = lambda z: (print(z, flush=True), log.append(z)); F = fo.Form(d['room'], d['bodies'], rho, d['mu'], mass=sc.mass(d, rho) if free else None, **f); pose, rate = (None, None) if free else (sc.pose(d), sc.rate(d))
    if jump:
        tj, va, vb = jump; V = np.array(d['move']['V'], float); q0 = np.array(d['q0'], float); R = sc.ramp; way = lambda t: va*R(min(t, tj))[0]+vb*max(t-tj, 0.); pose = lambda t: q0+way(t)*V; rate = lambda t: (va*R(t)[1] if t < tj-1e-12 else vb)*V
    m = new.March(F, d['q0'], pose, rate, sc.push_mean(d, rho) if free else None, range(len(d['bodies'])) if free else (), log=say, **kw); os.makedirs('out', exist_ok=True); t0 = time.time(); end = 'done'; n = int(round(T/dt)); L = lambda k: [np.ravel(h[k]).tolist() for h in m.hist]
    dump = lambda: json.dump(dict(scene=a[0], point=a[1], step=dt, options=a[2:], amounts=F.n, end=end, log=log, count={k: [v[0]/max(len(m.hist), 1), v[1]/max(len(m.hist), 1)] for k, v in new.CNT.items()}, t=[h['t'] for h in m.hist], force=L('force'), push=L('push'), places=L('q'), speeds=L('v'), books=[{k: h[k] for k in ('energy', 'rise', 'work', 'loss', 'book', 'carry_loss', 'gap', 'trials', 'step', 'wall', 'parts')} for h in m.hist]), open('out/%s.json' % tag, 'w'))
    try:
        while m.S['t'] < T-1e-9:
            h = m.advance(dt); i = len(m.hist)
            if i < 3 or i % 5 == 0 or free: print(tag, i, '%.4f' % h['t'], np.array2string(h['v'].ravel() if free else h['force'], precision=4, max_line_width=200), 'push', np.array2string(h['push'], precision=4, max_line_width=200) if not free else '-', 'rise %.1e of %.3g book %.0e gap %.2e trials %d carry %.1e wall %.1f' % (h['rise'], h['work'], h['book'], h['gap'], h['trials'], h['carry_loss'], h['wall']), m.trace if free else '', flush=True); dump()
    except st.Stop as e: end = 'STOP at t %.4f: %s' % (m.S['t'], e)
    dump(); print(tag, end.upper(), len(m.hist), 'sec %.0f GB %.2f' % (time.time()-t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
