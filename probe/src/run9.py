"""run9.py: the round 9 tests with fade9b.py (version 2) or, with v=1, fade9.py. One row a run into out/rows.jsonl, the numbers into out/<name>.npz
python run9.py TEST POINT [dt=.05] [c=1] [n=6] [places=17] [old=1] [T=1] [fault=1] ...
TEST: sweep-disc-x, sweep-box-t, ... (one step at each place) or glide-disc, spin-box, ... (march). truth/<TEST>-<POINT>*.npz is used where it is there"""
import sys, os, time, json, warnings, numpy as np
import scene9, rec
V2 = 'v=1' not in sys.argv
if V2: from fade9b import Form, one, march
else: from fade9 import Form, one, march
NAME = 'FADE-W2' if V2 else 'FADE-W1'
warnings.simplefilter('ignore')
def truth(*a, **k):
    try: return scene9.truth(*a, **k)
    except FileNotFoundError: return None
def grid(test, point, dt, o): b = dict(R=scene9.R) if 'disc' in test else dict(box=scene9.BOX); a0 = scene9.POINT[point]/scene9.DT; return Form(b, scene9.ROOM, a0, **{k: float(v) for k, v in o.items() if k in ('c', 'H', 'b0', 'depth', 'band', 'grade', 'first', 'n')})
def sweep(test, point, o):
    dt = float(o.get('dt', .05)); old = 'old' in o; F = grid(test, point, dt, o); a = scene9.POINT[point]/dt; c = float(o.get('c', 1)); P = scene9.PLACES[test]; k = int(o.get('places', 64)); P = P[::max(1, 64//k)]; C = [np.r_[z.bodies[0].pose.c, z.bodies[0].pose.th] for z in (scene9.one(test, q, point) for q in (0., 1.))]; pose = lambda q: C[0]+q*(C[1]-C[0]); R = []; name = '%s-%s-c%g-n%d%s%s%s' % (test, point, c, F.o['n'], '-old' if old else '', '' if dt == .05 else '-%g' % dt, o.get('tag', ''))
    U = scene9.one(test, 0., point, dt, True).hold['V'] if old else (1., 0, 0); fo = (lambda q: scene9.one(test, q, point, dt, True).old) if old else (lambda q: None); f = lambda q: vec(one(F, pose(q), a, fo(q), U))
    names = ['x', 'y', 'turn']+(['hold'] if old else []); pick = [slice(0, 2), slice(2, 4), slice(4, 5), slice(5, 7)][:len(names)]; vec = lambda r: np.r_[r['R'][:2, 0], r['R'][:2, 1], r['R'][2, 2], r['old'][:2] if old else []]; r = [rec.Rec(NAME, test+'/'+m, point, c, dt, n=F.o['n']) for m in names]; V = []; t = time.time()
    for i, q in enumerate(P):
        z = one(F, pose(q), a, fo(q), U, cond=True); v = vec(z); V.append(v)
        for g, p in zip(r, pick): g.add(q, v[p], unknowns=z['n'], rooms=z['rooms'], own=F.nb, points=z['points'], per_point=36, cond=z['hi']/z['lo'], low=z['lo'])
    T = [truth(test, point, m) for m in names]
    q = P[len(P)//2]+.003; s = one(F, pose(q), a, slope=True); d = C[1]-C[0]
    for i, (g, p) in enumerate(zip(r, pick)):
        own = [sum(d[k]*s['dR'][k] for k in range(3))[z] for z in (([0, 1], [0, 0]), ([0, 1], [1, 1]), ([2], [2]))][i] if i < 3 else None; g.zoom(lambda q: f(q)[p]); g.gradient(lambda q: f(q)[p], q, own=own); w = g.row(T[i]); w['name'] = name; w['sec'] = round(time.time()-t, 1); w['zoom'] = [g.z['first_pct'], g.z['left_pct']]; w['slope'] = g.g; rec.append(w, 'out/rows.jsonl'); print(rec.table([w]).split('\n')[-1], 'zoom %.2e -> %.2e' % tuple(w['zoom']), 'own %s ladder %s' % (g.g.get('own_pct'), g.g.get('ladder_pct')), flush=True)
    np.savez('out/'+name, q=P, V=np.array(V))
def go(test, point, o):
    dt = float(o.get('dt', .05)); F = grid(test, point, dt, o); m = scene9.march(test, point); c = float(o.get('c', 1)); fault = 'fault' in o; name = '%s-%s-%g-c%g-n%d%s%s' % (test, point, dt, c, F.o['n'], '-fault' if fault else '', o.get('tag', '')); t = time.time(); L = march(F, m, dt, m['rho'], float(o.get('T', m['T'])), plain=fault, say=int(o.get('say', 0)) or None)
    r = rec.Rec(NAME, test, point, c, dt, n=F.o['n'], fault=fault); r.start(L[0, 12]); g = slice(6, 7) if 'spin' in test else slice(4, 6)
    for z in L: r.add(z[0], z[g], energy=z[7], work=z[8], spent=z[9], handed=z[10], unknowns=z[13], points=z[14])
    w = r.row(truth(test, point)); w1 = r.row(truth(test, point, dt=dt, order=1, f='1' if point == 'FLAGSHIP' else '1.5')) if dt < .06 else {}; w['against_first_order'] = w1.get('err_worst'); w['against_mean'] = w1.get('err_mean'); w['books'] = float(abs(L[:, 7]+L[:, 9]+L[:, 11]-L[:, 10]-L[:, 8]).max()/abs(L[:, 8:10]).sum(1).mean()); w['core_loss'] = float(100*L[:, 11].sum()/abs(L[:, 8:10]).sum()); w['n_gauss'] = F.o['n']; w['rows'] = L[::max(1, len(L)//10)][:, [0, 4, 5, 6, 7]].tolist(); w['name'] = name; w['sec'] = round(time.time()-t, 1); rec.append(w, 'out/rows.jsonl'); print(name, rec.table([w]).split('\n')[-1], 'books %.1e' % w['books'], 'against first order', w['against_first_order'], w['sec'], 's', flush=True); np.savez('out/'+name, L=L)
def free(point, o):                                                   # a disc twice as heavy as the water, let go at speed 1 and turning rate 1
    dt = float(o.get('dt', .05)); F = grid('disc', point, dt, o); rho = scene9.POINT[point]; R = scene9.R; m = 2*rho*np.pi*R*R; L = march(F, dict(pose=lambda t: [3.65, 3.05, 0.], rate=lambda t: [1., 0, 1.]), dt, rho, float(o.get('T', 1)), body=(m, m*R*R/2)); E = np.r_[L[0, 12], L[:, 7]]; w = dict(name='free-disc-%s-%g-c%g' % (point, dt, F.o['c']), rises=int((np.diff(E) > 0).sum()), largest_rise=float(np.diff(E).max()/E[0]), E0=E[0], E1=E[-1], books=float(abs(L[:, 7]+L[:, 9]+L[:, 11]-L[:, 12]).max()/E[0]), core_loss_pct=float(100*L[:, 11].sum()/(E[0]-E[-1])), hand=float(abs(L[:, 10]/L[:, 12]-1).max()), speed=L[-1, 15:].tolist(), place=L[-1, 1:4].tolist()); rec.append(w, 'out/rows.jsonl'); print(json.dumps(w), flush=True)
def poses(kind, point, o):                                            # condition of the scaled matrix over 200 random places and turns
    F = grid(kind, point, .05, o); rng = np.random.default_rng(3); a = scene9.POINT[point]/.05; c = []
    for i in range(int(o.get('n_', 200))): z = one(F, np.r_[4+.2*rng.uniform(-1, 1), 3+.15*rng.uniform(-1, 1), rng.uniform(0, 1.57) if kind == 'disc' else rng.uniform(-.1, .1)], a, cond=True); c.append([z['lo'], z['hi'], z['n']])
    c = np.array(c); k = c[:, 1]/c[:, 0]; w = dict(name='poses-%s-%s-c%g' % (kind, point, F.o['c']), cond=[float(k.min()), float(np.median(k)), float(k.max())], low=[float(c[:, 0].min()), float(c[:, 0].max())], unknowns=[int(c[:, 2].min()), int(c[:, 2].max())]); rec.append(w, 'out/rows.jsonl'); print(json.dumps(w), flush=True)
if __name__ == '__main__': a = sys.argv[1:]; os.makedirs('out', exist_ok=True); o = dict(v.split('=') for v in a[2:]); free(a[1], o) if a[0] == 'free' else poses(a[0][6:], a[1], o) if a[0].startswith('poses') else (sweep if a[0].startswith('sweep') else go)(a[0], a[1], o)
