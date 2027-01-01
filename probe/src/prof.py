"""prof.py: where a step's time goes. python prof.py OUT.json SCENE POINT STEP STEPS [H=.25]  (FORM_THREADS=1: the parts inside the sums are told apart)"""
import sys, os, json, time, numpy as np
import tick as tk, pypardiso; tk.pardiso(pypardiso.PyPardisoSolver)
import cut as ct, form as fm, step as st, march, free as fr, soft as so, run
one = int(os.environ.get('FORM_THREADS', '1')) == 1
def count(r, F, p, V=None, c=None, only=None):
    w = 'N' if c is not None else 'MK'; n = len(p['X']); tk.N['points '+w] += n; tk.N['groups '+w] += len(p['grp'])-1; act = p['act']; k = act.sum(1)[p['own']]; tk.N['share fade '+w] = float((k > 1).mean()); tk.N['share room alone '+w] = float(((k == 1) & act[p['own'], 0]).mean()); tk.N['share coat alone '+w] = float(((k == 1) & ~act[p['own'], 0]).mean())
    f = np.zeros(len(act)); 
    for i, b in enumerate(F.tab): f += 12*(act[:, b] > 0)
    for b in range(F.nb): f += 4*((F.zd[b, 0] >= 0) & (act[:, b] > 0))
    m = f[p['own']]; tk.N['Gflop gram '+w] += 2*(4*m**2).sum()/1e9; tk.N['mean functions '+w] = float(m.mean())
def main(a):
    out, name, pt, dt, n = a[:5]; o = dict(z.split('=') for z in a[5:]); H = float(o.get('H', .25)); dt = float(dt); soft = name.startswith(('glide_soft', 'release', 'slide', 'press')); log = []
    for f in ('cut', 'refine', 'strips', 'fan', 'reaches'): tk.patch(ct, f, 'cut')
    tk.patch(fm.Form, '_put', 'cut'); tk.patch(fm.Form, 'pieces', 'arrays: pieces'); tk.patch(fm.Form, 'weak', 'arrays: weak law'); tk.patch(fm.Form, '_sum', 'arrays: sparse from blocks')
    tk.patch(fm.Form, 'mats', lambda s, p, V=None, c=None, only=None: 'sums: '+('matter' if only is not None else 'MK' if c is None else 'N')+(' rest' if one else ''), count)
    if one: tk.patch(fm.Form, 'weights', 'sums: weights (arrays)'); tk.patch(fm, '_mats', 'sums: functions and products (compiled)'); tk.patch(fm, '_field', 'sums: old flow at the points'); tk.patch(fm.Form, 'geo', 'arrays: places')
    tk.patch(st.Direct, '__init__', 'arrays: round the solves'); tk.patch(st.Direct, '__call__', 'long numbers in the solves'); tk.patch(st.Direct, 'free', 'arrays: round the solves'); tk.patch(st.Sim, 'carry', 'arrays: stage 1'); tk.patch(st.Sim, 'core', 'arrays: core')
    def after(s, w):
        z = tk.take(); z['wall'] = w; z['t']['rest of the step'] = w-sum(z['t'].values()); z['trials'] = TR[0]; TR[0] = 0; z['N'] = s.F.n; log.append(z); json.dump(dict(scene=name, point=pt, dt=dt, H=H, soft=soft, n=s.F.n, steps=log), open(out, 'w')); print('wall %.2f trials %d' % (w, z['trials']), {k: round(v, 3) for k, v in sorted(z['t'].items(), key=lambda q: -q[1])}, flush=True)
    TR = [0]; t0 = [None]; os_, oa = st.Sim.step, st.Sim.accept
    def step(s, *b, **k):
        if t0[0] is None: tk.take(); t0[0] = time.perf_counter()
        TR[0] += 1; return os_(s, *b, **k)
    def accept(s): w = time.perf_counter()-t0[0]; t0[0] = None; after(s, w); return oa(s)
    st.Sim.step, st.Sim.accept = step, accept; cnt = st.Sim.counts; st.Sim.counts = lambda s: {}
    al = st.Sim.alarm
    def alarm(s): t = time.perf_counter(); r = al(s); log[-1]['alarm wall'] = time.perf_counter()-t; return r
    st.Sim.alarm = alarm
    if soft: sys.argv = ['soft.py', 'open_soft.json:'+name, '--dt', str(dt), '--H', str(H), '--T', str(dt*int(n)), '--out', 'x.json']; so.main()
    else: sys.argv = ['run.py', 'open_scenes.json:'+name, '--point', pt, '--dt', str(dt), '--H', str(H), '--T', str(dt*int(n)), '--out', 'x.json']; run.main()
    print({k: round(v, 4) for k, v in sorted(log[-1]['n'].items())})
if __name__ == '__main__': main(sys.argv[1:])
