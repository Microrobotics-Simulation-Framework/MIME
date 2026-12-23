"""python go6.py TASKS.json OUT.jsonl [--part i/n] [--procs P] [--secs S]: run25.run on each task [cases module, case, pose name, pose, settings]; one JSON line a task as it ends; tasks already in OUT are skipped; no task is begun after S seconds.
Setting chain=B: the run stops after B seconds and saves its state; st/CASE_POSE_dDT.npz is gone on from when it is there"""
import json, os, sys, time, traceback, importlib
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ.setdefault(_k, '1')
key = lambda t: json.dumps([t[0], t[1], t[2], t[4]], sort_keys=True); T0 = time.time()
def one(a):
    t, end = a
    if time.time() > end: return t, None, 0
    import run25; mod = importlib.import_module(t[0]); t0 = time.time(); kw = dict(t[4]); b = kw.pop('chain', 0)
    if b: n = f"{t[1]}_{t[2]}_d{kw['dt']:g}.npz"; f = os.path.join('st', n); kw.update(save=n, load=f if os.path.exists(f) else None, budget=b)
    try: R = run25.run(mod, t[1], tuple(t[3]), **kw)
    except Exception as e: R = [dict(case=t[1], motion='-', error=repr(e), tb=traceback.format_exc()[-900:])]
    for r in R: r['pose_name'], r['set'], r['pose'] = t[2], t[4], [float(z) for z in t[3]]
    if b:
        for r in R: r['partial'] = r.get('steps', 0) < round(mod.CASES[t[1]]['T'] / kw['dt'])
    return t, R, time.time() - t0
def put(out, z):
    t, R, s = z
    if R is None: print('NOT BEGUN', t[1], t[2], t[4], flush=True); return
    with open(out, 'a') as f: f.write(json.dumps(dict(key=key(t), runs=R)) + '\n')
    r = R[0]; print(t[1], t[2], t[4], r.get('error', ''), 'levels', r.get('levels'), 'n', r.get('unknowns'), 'steps', r.get('steps'), 'stop', r.get('stop_reached'), 'it', r.get('iters'), 'piv', r.get('least_pivot'), 'tres', r.get('transport_residual'), round(s, 1), 's', r.get('peak_GB'), flush=True)
if __name__ == '__main__':
    a = sys.argv; g = lambda f, d: a[a.index(f) + 1] if f in a else d; T = json.load(open(a[1])); out = a[2]; i, n = map(int, g('--part', '0/1').split('/')); T = T[i::n]; P = int(g('--procs', 1)); end = T0 + float(g('--secs', 1e9)); have = {json.loads(l)['key'] for l in open(out)} if os.path.exists(out) else set(); T = [t for t in T if key(t) not in have]; print(len(T), 'tasks', flush=True)
    if P > 1:
        import multiprocessing as mp, run25
        with mp.get_context('spawn').Pool(P, maxtasksperchild=2) as pool:
            for z in pool.imap_unordered(one, [(t, end) for t in T], chunksize=1): put(out, z)
    else:
        for t in T: put(out, one((t, end)))
    print('all done')
