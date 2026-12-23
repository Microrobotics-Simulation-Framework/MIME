"""runs of a record or of the halving and doubling.  python records.py OUT.jsonl --letter S1,S2 --poses public,named --procs 4 [--part i/n] [--only case,case] [--arms "name=v,name=v+..."] [--sharp 0|1|2]   one JSON line a (case, pose, arm)"""
import argparse, json, os, sys, time, traceback
import numpy as np, cases25 as C, run25, model as M, space as Sp
def nlev(case, pose, kw): o = {**M.OPT, **kw}; s = M.Scene(case, pose, o); return len(s.cells()) - 1
def poselist(k, sets, kw):
    c = C.CASES[k]; h = kw.get('h', 1.); out = []
    if 'public' in sets: out += [(f'public{i}', p) for i, p in enumerate(C.poses(k))]
    if 'two' in sets: out += [(f'public{i}', p) for i, p in enumerate(C.poses(k)[:2])]
    if 'three' in sets: out += [(f'public{i}', p) for i, p in enumerate(C.poses(k)[:3])]
    if 'named' in sets:
        out += [(n + '@0', p) for n, p in C.named_poses(c, h).items()]; K = nlev(c, C.poses(k)[0], kw)
        for n in c.get('named', {}):
            q = K
            for _ in range(3): p = C.named_poses(c, h, h / 2 ** q)[n]; z = nlev(c, p, kw); ok = z == q; q = z if not ok else q; 
            if q: out.append((n + '@fine', C.named_poses(c, h, h / 2 ** q)[n]))
    return out
def task(a):
    k, n, p, kw, f = a; t = time.time()
    try: R = run25.run(C, k, p, **kw)
    except Exception as e: R = [dict(case=k, error=repr(e), tb=traceback.format_exc()[-600:])]
    for r in R: r['pose_name'], r['set'], r['pose'] = n, kw, [float(z) for z in p]
    with open(f, 'a') as g: g.write(json.dumps(R) + '\n')
    print(k, n, kw, R[0].get('error', ''), R[0].get('levels'), R[0].get('unknowns'), R[0].get('stop_reached'), round(time.time() - t), R[0].get('peak_GB'), flush=True)
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('out'); a.add_argument('--letter', default='S1,S2,S3,S5'); a.add_argument('--poses', default='public'); a.add_argument('--procs', type=int, default=4); a.add_argument('--part', default='0/1'); a.add_argument('--only', default=''); a.add_argument('--skip', default=''); a.add_argument('--arms', default=''); a.add_argument('--sharp', type=int, default=-1); a = a.parse_args(); T = []
    for k, c in C.CASES.items():
        if c['letter'] not in a.letter.split(',') or (a.only and k not in a.only.split(',')) or k in a.skip.split(','): continue
        if a.sharp >= 0 and not c.get('sharp'): continue
        if a.sharp < 0 and c.get('sharp') and not a.only: continue
        for arm in a.arms.split('+'):
            kw = {z.split('=')[0]: float(z.split('=')[1]) for z in arm.split(',') if z}
            if a.sharp > 0: kw['K_max'] = M.OPT['K_max'] + a.sharp
            T += [(k, n, p, kw, a.out) for n, p in poselist(k, a.poses.split(','), kw)]
    i, n = map(int, a.part.split('/')); T = T[i::n]; print(len(T), 'tasks', flush=True); task((*T[0][:4], os.devnull))
    if a.procs == 1: [task(t) for t in T]
    else:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(a.procs, maxtasksperchild=3) as P: P.map(task, T, chunksize=1)
