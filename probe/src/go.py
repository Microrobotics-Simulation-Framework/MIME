"""python go.py TASKS.json OUT.jsonl [--part i/n] [--secs S] [--procs P]: runs run25.run on each task [cases module, case, pose name, pose, settings]; resumes from OUT; one JSON line a task.
Settings that start with _ are controls made here, outside the code under test: _dist=1 puts 1 / distance to each piece in place of the surface integral."""
import json, os, sys, time, traceback, importlib
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ.setdefault(_k, '1')
def key(t): return json.dumps([t[0], t[1], t[2], t[4]], sort_keys=True)
def dist_phi():
    import numpy as np, space, geo
    @geo.jit
    def f(P, nown, X):
        A = np.zeros((len(X), nown, 3))
        for i in range(len(X)):
            b = np.full(nown, np.inf); fx = np.zeros(nown); fy = np.zeros(nown)
            for j in range(len(P)):
                k = int(P[j, 1]); d, x, y = geo.dist1(P[j], X[i, 0], X[i, 1])
                if d < b[k]: b[k] = d; fx[k] = x; fy[k] = y
            for k in range(nown): d = max(b[k], 1e-15); A[i, k, 0] = 1 / d; A[i, k, 1] = -(X[i, 0] - fx[k]) / d ** 3; A[i, k, 2] = -(X[i, 1] - fy[k]) / d ** 3
        return A
    old = space.phi; space.phi = f; return lambda: setattr(space, 'phi', old)
def one(t):
    import run25; mod = importlib.import_module(t[0]); t0 = time.time(); kw = {k: v for k, v in t[4].items() if k[0] != '_'}; undo = dist_phi() if t[4].get('_dist') else lambda: None
    try: R = run25.run(mod, t[1], tuple(t[3]), **kw)
    except Exception as e: R = [dict(case=t[1], motion='-', error=repr(e), tb=traceback.format_exc()[-900:])]
    undo()
    for r in R: r['pose_name'], r['set'], r['pose'] = t[2], t[4], [float(z) for z in t[3]]
    return t, R, time.time() - t0
def put(out, z):
    t, R, s = z
    with open(out, 'a') as f: f.write(json.dumps(dict(key=key(t), runs=R)) + '\n')
    r = R[0]; print(t[1], t[2], t[4], r.get('error', ''), 'levels', r.get('levels'), 'n', r.get('unknowns'), 'stop', r.get('stop_reached'), 'it', r.get('iters'), 'piv', r.get('least_pivot'), 'F', r.get('F'), round(s, 1), 's', r.get('peak_GB'), flush=True)
if __name__ == '__main__':
    a = sys.argv; g = lambda f, d: a[a.index(f) + 1] if f in a else d; T = json.load(open(a[1])); out = a[2]; i, n = map(int, g('--part', '0/1').split('/')); T = T[i::n]; S = float(g('--secs', 1e9)); P = int(g('--procs', 1)); have = set(); t0 = time.time(); long = 0
    if os.path.exists(out): have = {json.loads(l)['key'] for l in open(out)}
    T = [t for t in T if key(t) not in have]; print(len(T), 'tasks', flush=True)
    if P > 1:
        import multiprocessing as mp
        if T: put(out, one(T[0]))                                               # compiles once
        with mp.get_context('spawn').Pool(P, maxtasksperchild=4) as pool:
            for z in pool.imap_unordered(one, T[1:], chunksize=1): put(out, z)
        print('all done')
    else:
        for t in T:
            if time.time() - t0 + long > S: print('stopped, more to do'); break
            z = one(t); long = max(long, z[2]); put(out, z)
        else: print('all done')
