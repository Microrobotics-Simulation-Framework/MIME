"""Method 2: r4tron's fitted solver (copied unchanged: ref, fem, shape, iface): a new mesh every step, the old speed read where the fluid came from, first order.
python char.py OUT scene=str rho=1000 dt=.005 h=.4 p=4 eps=.005 lay=3"""
import sys, json, time, numpy as np
import scenes as sn, shp, ref, ngsolve as ng
a = dict(scene='str', rho='1000', dt='.005', h='.4', p='4', eps='.005', lay='3', T='')
for z in sys.argv[2:]:
    k, v = z.split('='); assert k in a, k; a[k] = v
sc = shp.scene(a['scene'], float(a['rho'])); dt = float(a['dt']); T = float(a['T'] or sc['T']); B = sc['bodies']; Z = np.zeros(3)
def solid(k, b): q = [*b['c'], b['th']]; s = sn.turned(b['shape'], q); d = s[0] == 'disc'; return dict(body=k, ref=list(b['c']), disc=s[1:] if d else None, rim=[] if d else [s], conv=[] if d else [s])
def fr(b): M = sn.mass(b, sc['rho']); return dict(free=dict(mass=M[0, 0], inertia=M[2, 2], load=b['load']))
S = dict(rho=sc['rho'], wall=dict(hull=sc['room'], blocks=[], rooms=[sc['room']], ends=[]), solids=[solid(k, b) for k, b in enumerate(B)], paths=[dict(v=[0]*3, a=[0]*3, om=0, ph=0, **(fr(b) if 'free' in b else {})) for b in B])
ref.pose = lambda s, t: np.array([Z if 'free' in b else sn.pose(b, t)-[*b['c'], b['th']] for b in B]); ref.rate = lambda s, t: np.array([Z if 'free' in b else sn.rate(b, t) for b in B])
t0 = time.time(); m = ref.March(S, dt, 0., float(a['h']), int(a['p']), float(a['eps']), float(a['lay']), carry=True)
m.q = np.array([b['V'] if 'free' in b else sn.rate(b, 0.) for b in B], float)
if sc['start'] == 'slow': m.u = m.f.solve(m.q.ravel())
else: m.u.vec[:] = 0; m.q[:] = 0
if sc['start'] == 'slow': F0 = m.f.force(m.u).reshape(-1, 3)
else: F0 = np.zeros((len(B), 3))
M = [sn.mass(b, sc['rho']) if 'free' in b else np.zeros((3, 3)) for b in B]
def row(F): e = m.f.moments(m.u); Q = m.P+[[*b['c'], b['th']] for b in B]; return dict(t=float(m.t), Q=Q.tolist(), U=m.q.tolist(), F=F.tolist(), K=e['K'], Kb=float(sum(.5*u@k@u for u, k in zip(m.q, M))), D=e['E'], P=-float((F*m.q).sum()))
rows = [row(F0)]; n = int(round(T/dt))
for i in range(n):
    rows.append(row(-m.step()))
    if i < 3 or i % max(1, n//12) == 0: r = rows[-1]; print('%.4f F %s U %s K %.4f D %.3f %ds' % (r['t'], np.round(r['F'], 3).tolist(), np.round(r['U'], 4).tolist(), r['K'], r['D'], time.time()-t0), flush=True)
json.dump(dict(rows=rows, args=a, scene=sc, method='char', unknowns=int(np.median(m.n)), sec=time.time()-t0, miss=int(m.miss)), open(sys.argv[1], 'w')); print('done', round(time.time()-t0), 's unknowns', int(np.median(m.n)))
