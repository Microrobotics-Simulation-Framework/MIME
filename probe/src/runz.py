"""run.py OUT key=value ...: scene=plate|cube|ball|two gap= gap2= tilt= at= off= pose= h= org=(b | x,y,z | seed, times h) reach= rich= n= beta= thin= win=a,b bits= most= sub=code,code again=n (points of the second look)"""
import sys, json, time
import numpy as np, scipy.linalg
import geo, mix
a = dict(scene='plate', gap='0.1', gap2='0.1', tilt='0,0,0', at='4,4', off='0,0', h='1', org='b', far='0', reach='1.25', rich='2', n='5', beta='3', eps='.3', thin='0', win='', bits='32', most='60', sub='', again='', least='30', warm='1'); a.update(q.split('=', 1) for q in sys.argv[2:]); v = lambda k: tuple(float(x) for x in a[k].split(','))
if 'pose' in a:
    from poses import POSES
    P = POSES[a['pose']]; a.update({k: ','.join(map(repr, np.atleast_1d(P[k]).tolist())) for k in ('gap', 'tilt', 'at')})
g, h = float(a['gap']), float(a['h']); base = mix.peak()
def scene(): return dict(plate=lambda: geo.plate(g, v('tilt'), v('at')), cube=lambda: geo.cube(g, v('at')), ball=lambda: geo.ball(g, v('at')), two=lambda: geo.two(g, float(a['gap2']), v('at'), v('off')))[a['scene']]()
if a['warm'] == '1':                                            # compile everything on a tiny room, so that later peaks are data only
    q = mix.Room(geo.plate(.5), 4., (0., 0., 0.), log=lambda *x, **k: None, n=2); q.setup(least=8); q.solve(2, log=lambda *x, **k: None); del q
warm = mix.peak(); sc = scene(); sc.strip = a.get('strip') == '1'; org = h * np.array([.37, .21, -.3]) if a['org'] == 'b' else np.array(v('org')) * h if ',' in a['org'] else np.random.default_rng(int(a['org'])).random(3) * h - h; c0 = time.process_time(); now0 = mix.now()
R = mix.Room(sc, h, org, int(a['far']), float(a['reach']), int(a['rich']), int(a['n']), float(a['beta']), float(a['eps']), int(a['thin']), v('win') if a['win'] else None, rule_sc=geo.plate(g, at=v('ruleat')) if 'ruleat' in a else None, noscalar=int(a.get('noscalar', -1)), smooth=a.get('smooth') == '1', caps=v('caps') if 'caps' in a else (.35, .1)); A = R.lv0; c1 = time.process_time(); pa = mix.peak(); live = lambda K: float(np.mean(K))
o = dict(args=a, cells=len(A.cells), rich=sum(any(k) for k in A.keys), unknowns=A.N, points=R.np, volume=R.vol, work=R.work, t=dict(boxes=R.tg, fields=R.tf, products=R.th, assembly=R.t_asm), base=base, warm=warm, peak_asm=pa, e0=np.diag(R.e0).tolist())
R.setup(int(a['bits']), int(a['least'])); c2 = time.process_time(); ps = mix.peak(); F = R.solve(int(a['most'])); c3 = time.process_time(); o['t'].update(patches=c2 - c1, set_up=c2 - c0, solve=c3 - c2); o.update(peak_set=ps, peak=mix.peak(), live=mix.now() - now0, store=R.store(), levels=[(len(l.cells), l.N) for l in R.lv], R=F.tolist(), steps=R.steps, tail=R.tail.tolist(), ran=R.ran, last=R.last, residual=R.true, sub={}, again={})
save = lambda: json.dump(o, open(sys.argv[1], 'w')); save(); print(np.diag(F), 'peak %.3f GB over warm %.3f stored %.3f' % (o['peak'] / 1e9, (o['peak'] - warm) / 1e9, o['store']['total'] / 1e9), {k: round(x) for k, x in o['t'].items()}, flush=True); x = R.x
for q in filter(None, a['again'].split(',')):
    n, _, be = q.partition(':'); n, _, cp = n.partition('/'); E = R.again(x, int(n), float(be) if be else None, caps=(.35, float(cp)) if cp else None); o['again'][q] = dict(R=E.tolist(), points=R.np2); print('again', q, np.diag(E) / np.diag(F) - 1, flush=True); save()
for q in filter(None, a['sub'].split(',')):
    C = R.sub(int(q)); R.setup(32, lv0=C); E = R.solve(int(a['most'])); o['sub'][q] = dict(R=E.tolist(), steps=R.steps, last=R.last, unknowns=C.N); print('list', q, np.diag(E) / np.diag(F) - 1, flush=True); save()
