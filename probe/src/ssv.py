"""ssv.py: a judge's driver for fade9b.py (form S: whole-cell point sums), fade9.py (form W, the older one, a control) and two.py (form N: sums on cut pieces, a control).
python ssv.py march F NAME OUT [cell=.5] [dt=.05] [n=6] [first=] [hard=1] [T=] [fault=1] [heavy=1.01] [fine=12] [every=4]   cell = the room's cell; fine: energies of the solved flow summed again with that many points a cell way
python ssv.py old NAME | ref NAME OUT q=0,.25 [hard=1] | slide F NAME OUT dense=0|1 [cell=] [n=] [zoom=1] [places=16]
python ssv.py gauge F NAME OUT [cell=] [ns=4,6,8] [fine=12] [q=0]: greatest and least of (energy by many points) / (energy by n points) over ALL flows of the form, at one place"""
import sys, json, math, time, os, resource, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
import scene8, scene9, jscn
G = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2)
def mod(F): return __import__(dict(S='fade9b', W='fade9')[F])
def form(F, d, o, a0, n=None, M=None):
    b = dict(R=d['R']) if 'R' in d else dict(box=(d['A'], d['H'])); room = tuple(d.get('room', (8., 6.))); c = float(o.get('cell', .5))
    if F == 'N': from run9 import form as f; k = {k: float(o[k]) for k in ('h0',) if k in o}; k.update(dict(rho=d['rho'], rb=0.) if a0 else {}); return f('disc', c, L=room, R=d['R'], **k) if 'R' in d else f('box', c, L=room, box=(d['A'], d['H']), **k)
    return (M or mod(F).Form)(b, room, a0, c=2*c, n=n or int(o.get('n', 6)), first=float(o['first']) if 'first' in o else None, depth=float(o['depth']) if 'depth' in o else None)
def march(F, name, out, o):
    d = jscn.load(name, int(o.get('hard', 0))); m = jscn.march(d); dt = float(o.get('dt', .05)); T = float(o.get('T', m['T'])); t0 = time.time(); R = []; fine = []; heavy = float(o.get('heavy', 1.))
    if F == 'N':
        from two import march as go; s = form(F, d, o, 1.); O = go(s, dt, T, m['pose'], m['rate'], fault='skew' if 'fault' in o else None); R = [dict(t=v['t'], F=np.asarray(v['F']).tolist(), E=v['E'], W=v['W'], D=v['D'], H=v['handed'], loss=v['loss'], E0=v['handed'], n=v['n'], pts=v['pts']) for v in O]
    else:
        M = mod(F); keep = []; a0 = d['rho']/dt
        class C(M.Form):
            def skew(s, T, x, q, w, *a): keep.append((x.copy(), np.array(q, float))); return super().skew(T, x, q, w, *a)
        s = form(F, d, o, a0, M=C); O = M.march(s, dict(pose=m['pose'], rate=m['rate']), dt, d['rho']*heavy, T, plain='fault' in o); R = [dict(t=v[0], F=v[4:7].tolist(), E=v[7], W=v[8], D=v[9], H=v[10], loss=v[11], E0=v[12], n=int(v[13]), pts=int(v[14])) for v in O]
        if int(o.get('fine', 0)):                    # the solved flow's own energies by more points
            f = form(F, d, o, a0, n=int(o['fine'])); g = form(F, d, o, a0)
            for i in range(len(keep)-1, 0, -int(o.get('every', 4))):
                x, q = keep[i]; v = []
                for z in (g, f): A, K = z.mats(z.tables(q)); v += [d['rho']*.5*float(x@(A@x)), float(x@(K@x))]; del A, K
                fine.append([i*dt, *v])
    json.dump(dict(form=F, name=name, o=o, dt=dt, d=d, rows=R, fine=fine, sec=time.time()-t0, gib=G()), open(out, 'w')); w = [abs(r['E']+r['D']+r['loss']-r['H']-r['W']) for r in R]; e = [r['H']-r['E0'] for r in R]; turn = np.mean([abs(r['W'])+abs(r['D']) for r in R])
    print(F, name, o, 'F', [(round(r['t'], 3), np.round(r['F'], 3).tolist()) for r in R[::max(1, len(R)//4)]], 'n', R[-1]['n'], 'pts', R[-1]['pts'], 'books %.1e carried %.1e of a step' % (max(w)/turn, max(e)/turn), 'fine/own energy, rubbed', [('%.4f' % (v[3]/v[1]), '%.4f' % (v[4]/v[2])) for v in fine], 'sec %.0f' % (time.time()-t0), G(), 'GiB', flush=True)
def place(d, q): return np.array([d['c'][0]+q*math.cos(d['way']), d['c'][1]+q*math.sin(d['way'])])
def setroom(d): r = d.get('room', [8., 6.]); scene9.ROOM = tuple(r); scene9.C0 = np.array([6., 6.] if r[0] > 9 else [4.15, 3.05])
_f = {}
def scene(name, d, q, dense, hard):
    setroom(d); c = place(d, q); b = scene9.body(jscn.shape(d), c, d['th']); s = dict(name=name, kind='dense' if dense else 'box', room=list(scene9.ROOM), mu=1., rho=d['rho']/.05 if dense else 0., bodies=[b], loads=scene9.loads([b])+([dict(name='old')] if dense else []))
    if dense: s['hold'] = dict(body=0, loads=['0x', '0y', '0t'], V=[math.cos(d['way']), math.sin(d['way']), 0.], read='force')
    S = scene8.Scene(s)
    if dense: f = 'old/%s%s.npz' % (name, '-h' if hard else ''); _f.setdefault(f, scene8.Field(f) if f not in _f else None); S.old = scene9.Shift(_f[f], c-scene9.C0)
    return S
def old(name, o):
    import ref8, gen8; hard = int(o.get('hard', 0)); d = jscn.load(name, hard); setroom(d); k = name+('-h' if hard else ''); s = gen8.make('dense', None, k, shape='disc' if 'R' in d else 'box', R=d.get('R'), A=d.get('A'), H=d.get('H'), density=d['rho'], way=d['way'], c=np.array(scene9.C0), th=d['th']); s['room'] = list(scene9.ROOM)
    os.makedirs('scenes', exist_ok=True); gen8.save(s); ref8.march(os.path.join('scenes', k+'.json')); os.makedirs('old', exist_ok=True); os.replace('scenes/old/%s.npz' % k, 'old/%s.npz' % k)
def ref(name, out, o):
    import truth9; hard = int(o.get('hard', 0)); d = jscn.load(name, hard); R = dict(q=[], rest=[], hold=[], rest0=[], hold0=[])
    for q in [float(v) for v in o['q'].split(',')]:
        R['q'].append(q)
        for z in (0, 1):
            S = scene(name, d, q, z, hard)
            for f, t in ((1.45, '0'), (1., '')): F = truth9.solve(S, f); v = (scene9.holding(S, F.P) if z else scene9.resistance(S, F.P)).tolist(); R[('hold' if z else 'rest')+t].append(v); print(q, z, f, np.round(np.array(v).ravel(), 5).tolist(), 'last %.0e' % F.last, G(), 'GiB', flush=True)
        json.dump(R, open(out, 'w'))
def slide(F, name, out, o):
    hard = int(o.get('hard', 0)); d = jscn.load(name, hard); den = int(o['dense']); al = d['rho']/.05 if den else 0.; s = form(F, d, o, 0. if F == 'N' else al); R = []; e = (math.cos(d['way']), math.sin(d['way'])); t0 = time.time(); nn = np.linalg.norm
    def val(q, mode):
        c = np.r_[place(d, q), d['th']]; u = scene(name, d, q, 1, hard).old if den else None; k = {}
        if F == 'N': from two import held; f = lambda v, w: held(s, c, al, v, w); v = f([*e, 0.], u) if den else np.stack([f(np.eye(3)[j], None) for j in range(3)], 1); k = dict(n=s.nun, pts=int(sum(s.npt)))
        else: z = mod(F).one(s, c, al, old=u, V=(*e, 0.), cond=mode == 'first'); v = z['old'] if den else z['R']; k = dict(n=z['n'], pts=int(z['points'])); k.update(dict(lo=float(z['lo']), hi=float(z['hi'])) if 'lo' in z else {})
        v = np.asarray(v, float); R.append(dict(q=float(q), mode=mode, v=v.tolist(), **k)); json.dump(dict(form=F, name=name, o=o, dense=den, rows=R), open(out, 'w')); return v[:2] if den else np.r_[v[:2, 0], v[:2, 1], v[2, 2]]
    N = int(o.get('places', 16)); Q = np.arange(N)/N; V = np.array([val(q, 'form' if i else 'first') for i, q in enumerate(Q)]); left = None
    if int(o.get('zoom', 0)):                        # a jump J between two places shows as 3 J in the fourth difference
        d4 = V[:-4]-4*V[1:-3]+6*V[2:-2]-4*V[3:-1]+V[4:]; m = nn(d4, axis=1)/nn(V[0]); left = []
        for i in np.argsort(-m)[:2]:
            for a in (i+1, i+2):
                A, B, FA, FB = Q[a], Q[a+1], V[a], V[a+1]
                for _ in range(14): h = (A+B)/2; f = val(h, 'zoom'); A, B, FA, FB = (A, h, FA, f) if nn(f-FA) > nn(FB-f) else (h, B, f, FB)
                left.append('%.1e' % (nn(FB-FA)/nn(V[0])))
        left = ('largest fourth difference/3 %.1e' % (m.max()/3), 'left by the zoom', left)
    print(F, name, o, 'first', np.round(V[0], 4).tolist(), 'spread', np.round(np.ptp(V, 0), 5).tolist(), 'cond', R[0].get('hi', 0)/R[0].get('lo', 1), 'n', R[0]['n'], 'pts', R[0]['pts'], left, round(time.time()-t0), 's', G(), 'GiB', flush=True)
def gauge(F, name, out, o):
    hard = int(o.get('hard', 0)); d = jscn.load(name, hard); q = float(o.get('q', 0)); p = np.r_[place(d, q), d['th']] if 'way' in d else np.r_[jscn.march(d)['pose'](q), []]; M = mod(F); a = d['rho']/.05; f = form(F, d, o, a, n=int(o.get('fine', 12))); Af = f.mats(f.tables(p)); R = []; mine = {}
    for n in [int(v) for v in o.get('ns', '4,6,8').split(',')]:
        s = form(F, d, o, a, n=n); An = s.mats(s.tables(p)); npts = s.np
        for nm, X, Y in (('mass', An[0], Af[0]), ('rubbing', An[1], Af[1]), ('step', a*An[0]+An[1], a*Af[0]+Af[1])):
            y = Y.diagonal(); x = X.diagonal(); on = np.flatnonzero((x > 0) & (y > 0)); on = on[on > 2]; made_up = int(((x > 0) & (y <= 0)).sum()); x = x[on]; off = int(((X.diagonal() <= 0) & (y > 0)).sum()); r_ = x/y[on]; least = float(r_.min()); most = float(r_.max()); D = sp.diags(y[on]**-.5); XX, YY = [(D@Z[on][:, on]@D).tocsc() for Z in (X, Y)]; v0 = np.random.default_rng(1).normal(size=len(on)); v = []
            lu = lambda Z: sla.splu(Z, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True))
            try: L = lu(XX); v.append(float(sla.eigsh(YY, 1, M=XX, Minv=sla.LinearOperator(XX.shape, L.solve), which='LA', v0=v0, tol=1e-4, maxiter=3000, return_eigenvectors=False)[0]))        # most energy the points miss
            except Exception as e: v.append('fails: '+str(e)[:60])
            try: L = lu(YY); v.append(float(sla.eigsh(XX, 1, M=YY, Minv=sla.LinearOperator(XX.shape, L.solve), which='LA', v0=v0, tol=1e-4, maxiter=3000, return_eigenvectors=False)[0]))        # most energy they make up
            except Exception as e: v.append('fails: '+str(e)[:60])
            R.append(dict(n=n, what=nm, unknowns=len(on), pts=npts, off=off, only_coarse=made_up, single=[least, most], missed=v[0], made=v[1])); print(F, name, o, R[-1], G(), 'GiB', flush=True); json.dump(dict(form=F, name=name, o=o, rows=R), open(out, 'w'))
def spike(F, name, out, o):
    """march to step i, then sum the solved flow's energies again with ever more points in the neighbourhood of the one room function that the points price worst: is the extra energy there, and where?"""
    d = jscn.load(name, int(o.get('hard', 0))); m = jscn.march(d); dt = float(o['dt']); i = int(o['i']); M = mod(F); keep = []; a0 = d['rho']/dt
    class C(M.Form):
        def skew(s, T, x, q, w, *a): keep.append((x.copy(), np.array(q, float))); return super().skew(T, x, q, w, *a)
    s = form(F, d, o, a0, M=C); M.march(s, dict(pose=m['pose'], rate=m['rate']), dt, d['rho'], (i+1)*dt); x, q = keep[i]; s = form(F, d, o, a0); T = s.tables(q); A, K = s.mats(T); E0, D0 = d['rho']*.5*float(x@(A@x)), float(x@(K@x)); f = form(F, d, o, a0, n=9); Tf = f.tables(q); Af, Kf = f.mats(Tf); e = x*x*Kf.diagonal(); e[:4+s.nb] = 0; j = int(e.argmax()); R = dict(name=name, o=o, E=E0, D=D0, coefficient=float(x[j]), own=float(K.diagonal()[j]), share=[]); g = [t[:, [j]].toarray().ravel() for t in Tf]; hit = np.flatnonzero((abs(g[0])+abs(g[1]) > 0) & (f.W > 0)); c = f.X[hit].mean(0); lo, hi = f.X[hit].min(0)-.05, f.X[hit].max(0)+.05; del T, A, K, Tf, Af, Kf
    R['where'] = [c.tolist(), lo.tolist(), hi.tolist()]; ca, sa = np.cos(q[2]), np.sin(q[2]); Rm = np.array([[ca, -sa], [sa, ca]])
    for n in (6, 9, 12, 16, 24, 32):
        f = form(F, d, o, a0, n=n); X = f.Xb@Rm.T+q[:2]; k = ((X > lo) & (X < hi)).all(1); r = ((f.Xr > lo) & (f.Xr < hi)).all(1); f.Xb, f.Wb, f.Xr, f.Wr = f.Xb[k], f.Wb[k], f.Xr[r], f.Wr[r]; f.W0r = np.r_[0*f.Wb, f.Wr]; T = f.tables(q); u, v = T[0]@x, T[1]@x; h = 4*(T[3]@x)**2+((T[4]-T[2])@x)**2; seen = int((abs(T[0][:, [j]].toarray().ravel()) > 0).sum()); y = x.copy(); y[j] = 0; h1 = 4*(T[3]@y)**2+((T[4]-T[2])@y)**2
        R['share'].append(dict(n=n, points=len(f.W), seen=seen, E=float(d['rho']*.5*(f.W*(u*u+v*v)).sum()), D=float((f.W*h).sum()), D_without=float((f.W*h1).sum()), fastest=float(np.sqrt(u*u+v*v).max()))); print(name, R['share'][-1], flush=True)
    json.dump(R, open(out, 'w')); print(F, name, o, 'whole E %.6g D %.6g coefficient %.3g own %.3g where' % (E0, D0, x[j], R['own']), np.round(c, 3).tolist(), G(), 'GiB', flush=True)
if __name__ == '__main__':
    k = sys.argv[1]; a = [v for v in sys.argv[2:] if '=' not in v]; o = dict(v.split('=') for v in sys.argv[2:] if '=' in v)
    dict(old=lambda: old(a[0], o), ref=lambda: ref(a[0], a[1], o), march=lambda: march(*a, o), slide=lambda: slide(*a, o), gauge=lambda: gauge(*a, o), spike=lambda: spike(*a, o))[k]()
