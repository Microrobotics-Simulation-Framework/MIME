"""jsw.py: one-step slides over one cell on a slant. python jsw.py old NAME (the old flow) | ref NAME OUT q=0,.25,.. | form F NAME OUT cell=1 part=0/4 [zoom=1] | grad F NAME OUT cell=1 q=.31
rest: density 0, resistance (3 x 3). hold: force x, y that holds the body at speed 1 along the slide when the water brings the old flow moved with it."""
import sys, os, json, time, math, importlib, resource, numpy as np
import scene8, scene9, jscn, gen8, fem8
from scene8 import Scene
from jm import MOD, per_point
_f = {}
def scene(n, q, dense, hard=0):
    d = jscn.load(n, hard); e = np.array([math.cos(d['way']), math.sin(d['way'])]); c = np.array(d['c'])+q*e; b = scene9.body(jscn.shape(d), c, d['th']); L = scene9.loads([b]); al = d['rho']/.05 if dense else 0.; s = dict(name=n, kind='dense' if dense else 'box', room=[8., 6.], mu=1., rho=al, bodies=[b], loads=L+([dict(name='old')] if dense else []))
    if dense: s['hold'] = dict(body=0, loads=['0x', '0y', '0t'], V=[*e, 0.], read='force')
    S = Scene(s)
    if dense:
        f = 'old/%s%s.npz' % (n, '-h' if hard else ''); _f.setdefault(f, scene8.Field(f) if f not in _f else None); S.old = scene9.Shift(_f[f], c-scene9.C0)
    return S
def old(n, hard=0):
    import ref8; d = jscn.load(n, hard); k = n+('-h' if hard else ''); s = gen8.make('dense', None, k, shape='disc' if 'R' in d else 'box', R=d.get('R'), A=d.get('A'), H=d.get('H'), density=d['rho'], way=d['way'], c=np.array(scene9.C0), th=d['th']); os.makedirs('scenes', exist_ok=True); gen8.save(s); ref8.march(os.path.join('scenes', k+'.json')); os.makedirs('old', exist_ok=True); os.replace('scenes/old/%s.npz' % k, 'old/%s.npz' % k)
def read(S, P): return (scene9.holding(S, P) if 'old' in S.names else scene9.resistance(S, P)).tolist()
def solve(M, S, cell): t = time.time(); r = M.solve(S, cell); f = r.get('form'); return read(S, r['P']), dict(n=int(r['n']), pts=int(r['pts']), steps=r.get('steps'), sec=round(time.time()-t), warn=[str(v)[:90] for v in r.get('warn') or []], gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1))
def main():
    k = sys.argv[1]; a = [v for v in sys.argv[2:] if '=' not in v]; o = dict(v.split('=') for v in sys.argv[2:] if '=' in v); hard = int(o.get('hard', 0)); cell = float(o.get('cell', 1)); den = [int(v) for v in o.get('dense', '0,1').split(',')]
    if k == 'old': return old(a[0], hard)
    if k == 'ref':
        import truth9; R = dict(q=[], rest=[], hold=[], rest0=[], hold0=[])
        for q in [float(v) for v in o['q'].split(',')]:
            R['q'].append(q)
            for z in den:
                S = scene(a[0], q, z, hard)
                for f, t in ((1.45, '0'), (1., '')): F = truth9.solve(S, f); R[('hold' if z else 'rest')+t].append(read(S, F.P)); print(q, z, f, np.round(np.array(R[('hold' if z else 'rest')+t][-1]).ravel(), 5).tolist(), 'last %.0e' % F.last, flush=True)
            json.dump(R, open(a[1], 'w'))
        return
    M = importlib.import_module(MOD[a[0]]); out = a[2]; R = []
    def f(q, z):
        v, c = solve(M, scene(a[1], q, z, hard), cell); R.append(dict(form=a[0], scene=a[1], cell=cell, hard=hard, mode=k, dense=z, q=q, v=v, **c)); json.dump(R, open(out, 'w')); print(k, q, z, np.round(np.array(v).ravel(), 6).tolist(), c, flush=True); return np.array(v) if z else np.diag(np.array(v))
    if k == 'form':
        i, n = map(int, o.get('part', '0/1').split('/')); [f(float(q), z) for q in (np.arange(16)/16)[i::n] for z in den]
    if k == 'zoom':                                # between a and b: halve, keeping the half that changes more
        z = den[0]; A, B = float(o['a']), float(o['b']); FA, FB = f(A, z), f(B, z); nn = np.linalg.norm
        for _ in range(int(o.get('k', 10))): m = (A+B)/2; F = f(m, z); A, B, FA, FB = (A, m, FA, F) if nn(F-FA) > nn(FB-F) else (m, B, F, FB)
    if k == 'grad':
        for q in [float(v) for v in o['q'].split(',')]:
            for z in den: f(q, z); f(q, z); [f(q+s*e, z) for e in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5) for s in (1, -1)]
if __name__ == '__main__': main()
