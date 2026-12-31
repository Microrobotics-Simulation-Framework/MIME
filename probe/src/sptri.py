"""sp_.py SCENE key=value: march of the frozen split-triangle form (mtri.py) on a drawn scene; json to out/. more=9,13: viscous loss and moving energy at the end summed again with that many points a side"""
import sys, json, os, time, resource, numpy as np, multi as m, mtri, sc
from mtri import TriB, ManyT, Disc
OWN = dict(room=[8, 6], bodies=[{'R': .8}, {'box': [2, 1.6]}], q0=[[3.63, 2.27 + .808, 0], [3.03, 1.47, 0]], move=dict(kind='line', V=[[1, 0, 0], [0, 0, 0]]), rho=100, T=.9)     # its own corner scene
def build(d, o):
    f = lambda k, v: float(o.pop(k, v)); H = f('H', .5); two = len(d['bodies']) > 1; lay = f('lay', (1.2 if H > .3 else .8) if two else 3 * H); B = min(f('B', 2 * H), lay); bod = []; a = dict(hc=f('hc', .004), h0=f('h0', .25), gr=f('gr', .6), lev=f('lev', 1)); lvd = f('levd', H / .25 if H > .3 else 1)
    for b in d['bodies']:
        if 'R' in b: bod.append(Disc(b['R'], lay, B, H, h0=.015, g=.4, lev=lvd)); continue
        w, h = b['box']; bod.append(TriB(np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2, lay, B, **a))
    sh = np.array([f('sx', 0), f('sy', 0), 0]); p, r = sc.motion(d); s = ManyT(tuple(d['room']), H, bod, rho=float(d['rho']), rb=0., gs=6, gt=6, gr=8); s.ng = int(o.pop('ng', 5)); s.chi0 = .4; return s, (lambda t: p(t) + sh), r, float(o.pop('T', d['T']))
def main(a):
    o = dict(v.split('=') for v in a[1:]); more = [int(v) for v in o.pop('more', '').split(',') if v]; tag = 'p-' + '-'.join(v for v in a if v[:4] != 'more').replace('=', ''); dt = float(o.pop('dt', .05)); m.SLOPE = 1; d = OWN if a[0] == 'own' else sc.load(a[0]); s, pose, rate, T = build(d, o); assert not o, o; os.makedirs('out', exist_ok=True); t0 = time.time(); R = []; wet = []; dry = sum(np.pi * b['R']**2 if 'R' in b else np.prod(b['box']) for b in d['bodies']); full = np.prod(d['room']) - dry
    def say(r): wet.append(s.wet / full - 1); R.append({k: np.asarray(v).tolist() for k, v in r.items()}); json.dump(R, open('out/%s.json' % tag, 'w'))
    m.march2(s, dt, T, pose, rate, say=say); W = np.mean([abs(r['W']) for r in R]); print(tag, 'steps', len(R), 'false worst %.1e' % (max(r['false'] for r in R) / W), 'book %.0e' % (max(abs(r['book']) for r in R) / W), 'lost %.1f%%' % (100 * sum(r['loss1'] + r['loss2'] for r in R) / W / len(R)), 'n', R[0]['n'], R[-1]['n'], 'left out by place', s.N - R[0]['n'], s.N - R[-1]['n'], 'pts', R[-1]['pts'], 'area off %.1e' % max(map(abs, wet)), 'lost points', sum(getattr(b, 'lost', 0) for b in s.B), 'sec %.0f GB %.2f' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20), flush=True)
    if more:
        x = s.x; q = pose(R[-1]['t']); e = []
        for n in [s.ng] + more: s.ng = n; M, K = s.assemble(q); e.append((x @ K @ x, x @ M @ x)); print(tag, 'a side', n, 'loss over own %.6f energy %.6f' % (e[-1][0] / e[0][0], e[-1][1] / e[0][1]), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
