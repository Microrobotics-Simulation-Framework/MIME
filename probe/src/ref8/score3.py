"""score3.py: judge a form in 3-D, single steps.
python score3.py FORM.py scenes3/box3.json [...] [cell=1/.67] [lift=1/10/.1] [out=res3.jsonl] [any=key passed on]      FORM.py: solve(scene, cell, **options) -> dict, as in the plane (IFACE3D.md)
python score3.py merge NAME ...  joins refs3/NAME_q*.npz (made by ref3.py) into refs3/NAME.npz"""
import sys, os, json, time, glob, importlib.util, resource, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scene3 import Scene3
TOLD = ('press-1-0.1-1000',)      # the one line changed from the frozen judge: the dense boxes have a right reference now (ADDED.md)
sym = lambda P: (np.asarray(P, float)+np.asarray(P, float).T)/2
def lines(cell): return (5., 10.) if cell > .6 else (2.5, 5.)
def mixtures(P, Q): d = 1/np.sqrt(np.diag(Q)); w, V = np.linalg.eigh(sym(Q)*d*d[:, None]); k = w > 1e-7*w.max(); V = V[:, k]/np.sqrt(w[k]); e = 100*np.linalg.eigvalsh(V.T@(sym(P)*d*d[:, None])@V)-100; return [round(float(e[0]), 2), round(float(e[-1]), 2)]
def held(S, P):                                    # force (3) and torque (3) that hold body 0 at its speed V = (Vx, Vy, Vz, wx, wy, wz)
    i = [j for j, n in enumerate(S.names) if n != 'old'][:6]; o = S.names.index('old'); A = np.stack([S.resultant(j, 0) for j in i], 1); P = sym(P); f = np.linalg.solve(P[np.ix_(i, i)], A.T@np.array(S.hold['V'], float)-P[i, o]); return A@f
def compare(S, P, Q):
    m = [j for j, n in enumerate(S.names) if n != 'old']; P, Q = np.asarray(P, float), np.asarray(Q, float); e = 100*np.diag(P)/np.diag(Q)-100; r = dict(single={S.names[j]: round(float(e[j]), 2) for j in m}, mix=mixtures(P[np.ix_(m, m)], Q[np.ix_(m, m)])); r['worst'] = max(abs(v) for v in r['single'].values()); r['worst_mix'] = max(map(abs, r['mix']))
    if S.hold: a, b = held(S, P), held(S, Q); j = slice(3, 6) if S.hold['read'] == 'torque' else slice(0, 3); V = np.array(S.hold['V'], float); r['hold'] = round(float(100*((a-b)@V)/(b@V)), 2); r['hold_vector'] = round(float(100*np.linalg.norm((a-b)[j])/np.linalg.norm(b[j])), 2); r['worst'] = max(r['worst'], r['hold_vector'])
    return r
def refer(S):
    z = np.load(os.path.join(HERE, 'refs3', S.name+'.npz'))
    if 'err' in z: return z, (float(z['own']), float(z['own']))
    c = compare(S, z['P0'], z['P']); return z, (c['worst'], c['worst_mix'])
def merge(n):
    f = sorted(glob.glob(os.path.join(HERE, 'refs3', n+'_q*.npz')), key=lambda s: float(s.split('_q')[1][:-4])); S = Scene3(os.path.join(HERE, 'scenes3', n+'.json')); A = [np.load(v) for v in f]; h = [float(v.split('_q')[1][:-4]) for v in f]; np.savez(os.path.join(HERE, 'refs3', n+'.npz'), P=A[0]['P'], P0=A[1]['P'], R=A[0]['R'], b=A[0]['b'], names=A[0]['names'], q=np.array(h)); c = compare(S, A[1]['P'], A[0]['P']); print('%-14s sizes %s own error: single %.2f mixture %s hold %s' % (n, h, max(map(abs, c['single'].values())), c['mix'], c.get('hold_vector')), np.round(held(S, A[0]['P']), 2) if S.hold else '')
def main(form, files, o):
    s = importlib.util.spec_from_file_location('form', form); F = importlib.util.module_from_spec(s); sys.path.insert(0, os.path.dirname(os.path.abspath(form))); s.loader.exec_module(F); out = o.pop('out', None); cells = [float(v) for v in o.pop('cell', '1').split('/')]; lifts = [float(v) for v in o.pop('lift', '1').split('/')]; opt = {k: float(v) for k, v in o.items()}
    for f in files:
        S = Scene3(f); z, own = refer(S); base = {}
        for h in cells:
            for l in lifts:
                t = time.time()
                try:
                    r = F.solve(S, 2/3 if abs(h-2/3) < .01 else h, lift=l, **opt); c = compare(S, r['P'], z['P']); a, b = lines(h); ok = own[0] <= a/5 and own[1] <= b/5 and S.name not in TOLD; miss = c['worst'] > a or c['worst_mix'] > b; d = dict(scene=S.name, cell=h, lift=l, **opt, verdict=('MISS' if miss else 'pass') if ok else 'not judged', **c, own=[round(v, 2) for v in own], **{k: r.get(k) for k in ('n', 'pts', 'steps', 'stored', 't_setup', 't_solve', 'warn')})
                    if l == 1: base[h] = np.diag(np.asarray(r['P'], float))
                    elif h in base: q = 100*np.diag(np.asarray(r['P'], float))/base[h]-100; d['moved_by_lift'] = round(float(np.nanmax(abs(q))), 3)
                except Exception as ex: import traceback; traceback.print_exc(); d = dict(scene=S.name, cell=h, lift=l, **opt, verdict='MISS', failed=repr(ex)[:300])
                d.update(sec=round(time.time()-t, 1), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1)); print(json.dumps(d), flush=True)
                if out: open(out, 'a').write(json.dumps(d)+'\n')
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'merge': [merge(n) for n in a[1:]]
    else: main(a[0], [v for v in a[1:] if v.endswith('.json')], dict(v.split('=', 1) for v in a[1:] if '=' in v))
