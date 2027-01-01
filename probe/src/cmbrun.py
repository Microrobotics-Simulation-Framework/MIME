"""cmbrun.py SCENE POINT tag=NAME dt=.05 [th=.875 wind=rub passes=1 end=0 T= turn=a,b room=p,q level= n= g= sc= ...]: one told scene -> out/NAME.json
turn: the lie of round bodies' grids, in sides; room: the room's inner lines moved by p, q of a cell (walls and bodies stay: the same scene on another lie of the grid)"""
import sys, os, json, time, resource, numpy as np, scene10 as sc, grid as gr, form as fo, step as st, cmb
def main(a):
    o = dict(z.split('=', 1) for z in a[2:]); tag = o.pop('tag'); d = sc.load(a[0]); rho = d['rho'][a[1]]; dt = eval(o.pop('dt', '.05')); kw = dict(th=float(o.pop('th', .875)), wind=o.pop('wind', 'rub'), passes=int(o.pop('passes', 1)), end=bool(int(o.pop('end', 0)))); T = float(o.pop('T', d['T'])); turn = [float(z) for z in o.pop('turn', '0').split(',')]; sh = [float(z) for z in o.pop('room', '0,0').split(',')]; f = dict(level=float(o.pop('level', 1)), **{k: float(v) for k, v in o.items()})
    if a[1] == 'HARD': f.setdefault('n', 64)
    for b, z in enumerate(turn): d['q0'][b][2] += z*2*np.pi/f.get('n', 32)
    def room(W, Hh, H, sw, g):
        def line(A, p): e = gr.layers(sw, g, 9e9, A/2, H); m = A-2*e[-1]; n = max(int(round(m/H)), 1); i = np.arange(n+1)/n*m; i[1:-1] += p*m/n; return np.concatenate([e[:-1], e[-1]+i[:-1], (A-e)[::-1]])
        x, y = line(W, sh[0]), line(Hh, sh[1]); X = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2); return gr.Grid(X, gr.lattice(len(x)-1, len(y)-1))
    gr.room = room if any(sh) else gr.room
    F = fo.Form(d['room'], d['bodies'], rho, d['mu'], **f); m = cmb.March3(F, d['q0'], sc.pose(d), sc.rate(d), alarm=False, **kw); os.makedirs('out', exist_ok=True); t0 = time.time(); end = 'done'; n = int(round(T/dt))
    dump = lambda: json.dump(dict(scene=a[0], point=a[1], step=dt, options=a[2:], amounts=F.n, end=end, count={k: [v[0]/max(len(m.hist), 1), v[1]/max(len(m.hist), 1)] for k, v in cmb.CNT.items()}, wall=float(np.median([h['wall'] for h in m.hist])) if m.hist else 0, R=[dict(t=h['t'], F=h['force'].tolist(), push=h['push'].tolist(), parts=h['parts'], E=h['energy'], rise=h['rise'], work=h['work'], loss=h['loss'], book=h['book'], rat=h['rat']) for h in m.hist]), open('out/%s.json' % tag, 'w'))
    try:
        for i in range(n):
            h = m.advance(dt)
            if i == 0: cmb.CNT.pop('x', None)
            if i < 2 or i % 5 == 4: print(tag, i+1, '%.4f' % h['t'], np.array2string(h['force'], precision=4, max_line_width=200), 'rise %.1e of %.3g books %.0e rat %.1f wall %.1f' % (h['rise'], h['work'], h['book'], h['rat'], h['wall']), flush=True); dump()
    except st.Stop as e: end = 'STOP at t %.4f: %s' % (m.t, e)
    dump(); print(tag, end.upper(), len(m.hist), 'sec %.0f GB %.2f' % (time.time()-t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
