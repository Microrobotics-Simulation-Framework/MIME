"""gen3.py: writes scenes3/NAME.json: python gen3.py. Soft scenes are r7rfs's own (same numbers, same references); rigid ones and those with an old flow are new here.
make3(kind, seed): fresh ones for the scorers (seeds 1000 and more; under 1000 practice)."""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); H = (1., .8, .6); C = (3.87, 3.11, 3.06)
def rotm(axis, a): n = np.array(axis, float); n = n/np.linalg.norm(n); X = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]]); return (np.eye(3)+np.sin(a)*X+(1-np.cos(a))*X@X).tolist()
def bd(name, shape, ratio, c, rho, **k): return dict(name=name, shape=shape, ratio=ratio, c=[float(v) for v in c], rho=float(rho), **k)
def six(b, vol):                                   # three pushes, three turns, each spread evenly
    L = []; z = np.zeros((3, 3)).tolist(); p = lambda f, A: [dict(on=b['name'], f0=(np.array(f, float)/vol).tolist(), A=(np.array(A, float)/vol).tolist(), c=b['c'])]
    for i, n in enumerate('xyz'): L.append(dict(name=b['name']+'_push_'+n, parts=p(np.eye(3)[i], z)))
    for i, n in enumerate('xyz'): e = np.eye(3)[i]; L.append(dict(name=b['name']+'_turn_'+n, parts=p((0, 0, 0), [[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]])))
    return L
def rig(name, kind, shape, c, al, old=None, **k):
    b = bd('body', shape, 'rigid', c, 0., **k); v = 4/3*np.pi*k['R']**3 if shape == 'ball' else 8*np.prod(k['half']); s = dict(name=name, kind=kind, room=[8., 6., 6.], al=float(al), bodies=[b], loads=six(b, v))
    if old: s['loads'].append(dict(name='old')); s['old'] = 'old/%s.npz' % name; s['hold'] = dict(V=old['V'], read='torque' if any(old['V'][3:]) else 'force'); s['step'] = old
    return s
def floor(half, Q, gap): return gap+float(np.abs(np.array(Q))[2]@np.array(half))
def rfs(name, soft):                               # one of r7rfs's scenes
    d = soft.get(name); B = [bd(b['name'], 'bent' if b['kind'] == 'bent' else 'box', b['ratio'], b['c'], d['al'], half=b['half'], **(dict(Rad=b['Rad']) if b['kind'] == 'bent' else dict(Q=b['Q']))) for b in d['bodies']]; return dict(name=name, kind='soft '+name.split('-')[0], room=d['room'], al=d['al'], bodies=B, loads=[dict(name=k, parts=v) for k, v in d['loads'].items()], from_='r7rfs')
def core():
    S = []; I = np.eye(3).tolist(); T = rotm((1, 2, 3), .6); st = lambda d, V: dict(density=float(d), dt=.05, steps=10, V=[float(v) for v in V])
    S += [rig('ball3', 'ball', 'ball', C, 0, R=1.), rig('ball3-dense', 'ball', 'ball', C, 2000, R=1.), rig('box3', 'box', 'box', C, 0, half=H, Q=I), rig('box3-dense', 'box', 'box', C, 2000, half=H, Q=I), rig('tilt3', 'box', 'box', C, 0, half=H, Q=T), rig('tilt3-dense', 'box', 'box', C, 2000, half=H, Q=T)]
    S += [rig('floor3', 'floor', 'box', (3.87, 3.11, .1+.6), 0, half=H, Q=I)]; Q = rotm((1, 2, 0), .2); S += [rig('floor3-tilt', 'floor', 'box', (3.87, 3.11, floor(H, Q, .05)), 0, half=H, Q=Q), rig('floor3-ball', 'floor', 'ball', (3.87, 3.11, 1.05), 0, R=1.)]
    for d in (100, 1000): S += [rig('ball3-%d' % d, 'old flow', 'ball', (4., 3., 3.), d/.05, st(d, (1, 0, 0, 0, 0, 0)), R=1.), rig('box3-%d' % d, 'old flow', 'box', (4., 3., 3.), d/.05, st(d, (1, 0, 0, 0, 0, 0)), half=H, Q=I), rig('turn3-%d' % d, 'old flow', 'box', (4., 3., 3.), d/.05, st(d, (0, 0, 0, 0, 0, 1)), half=H, Q=I)]
    return S
SOFT = ['block-100-0.35-0', 'block-100-0.35-1000', 'cant-10000-0', 'sheet-100-0.1-3.0-None-0', 'sheet-100-0.1-3.0-0.1-0', 'sheet-10000-0.1-3.0-0.1-0', 'press-100-0.1-0', 'press-100-0.03-0', 'press-1-0.1-1000']
def make3(kind, seed):
    r = np.random.default_rng([83, seed]); u = r.uniform; c = (u(3.6, 4.4), u(2.8, 3.2), u(2.8, 3.2)); h = (u(.8, 1.2), u(.6, .9), u(.45, .7)); Q = rotm(r.standard_normal(3), u(.1, .8)); al = float('%.3g' % 10**u(2, 3.4)) if r.random() < .5 else 0; n = '%s-%d' % (kind, seed)
    if kind == 'ball3': return rig(n, 'ball', 'ball', c, al, R=u(.6, 1.1))
    if kind == 'box3': return rig(n, 'box', 'box', c, al, half=h, Q=Q if seed % 2 else np.eye(3).tolist())
    if kind == 'floor3': Q = rotm((*r.standard_normal(2), 0), u(0, .3)); return rig(n, 'floor', 'box', (c[0], c[1], floor(h, Q, 10**u(-1.5, -.7))), 0, half=h, Q=Q)
    raise ValueError('soft kinds: r7rfs/pub/softscene.py fresh-KIND-SEED (press, block, sheet, bent, frame); old flow: set by hand')
def save(s): os.makedirs(os.path.join(HERE, 'scenes3'), exist_ok=True); json.dump(s, open(os.path.join(HERE, 'scenes3', s['name']+'.json'), 'w'), separators=(',', ':')); print(s['name'], s['kind'], 'al', s['al'], 'loads', len(s['loads']))
if __name__ == '__main__':
    if len(sys.argv) > 2: [save(make3(k, int(n))) for k, n in zip(sys.argv[1::2], sys.argv[2::2])]
    else:
        [save(s) for s in core()]; f = os.path.join(HERE, '../../r7rfs'); sys.path.insert(0, f+'/pub'); import softscene
        for n in SOFT:
            save(rfs(n, softscene)); z = np.load(f'{f}/ref/{n}.npz'); os.makedirs(os.path.join(HERE, 'refs3'), exist_ok=True); s = rfs(n, softscene); assert [l['name'] for l in s['loads']] == [str(v) for v in z['names']]; d = np.diag(z['C']); np.savez(os.path.join(HERE, 'refs3', n+'.npz'), P=z['C'], err=z['err_C'], names=z['names'], own=float((np.diag(z['err_C'])/d).max()*100))
