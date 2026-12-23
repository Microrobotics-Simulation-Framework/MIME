"""S6 runs that stop at a time budget, save their state and go on from it in the next arm.
python chain.py OUT.jsonl --case K --poses 0,1 --dt D [--set name=v,..] [--budget S] [--procs N]
A state st/K_pP_dD[tag].npz is gone on from when it is there; the new state is written beside OUT.  A run that has not reached the case's end says "partial": true"""
import argparse, json, os, traceback
import numpy as np, cases25 as C, motion, softmove, soft
def one(a):
    k, p, d, kw, tag, budget, out = a; n = f'{k}_p{p}_d{d}{tag}.npz'; c = C.CASES[k]; q = C.poses(k)[p]; f = os.path.join('st', n); N = round(c['T'] / float(d))
    try: r = motion.run(c, q, dt=float(d), save=n, load=f if os.path.exists(f) else None, budget=budget, **kw)[0]
    except Exception as e: r = dict(error=repr(e), tb=traceback.format_exc()[-600:], dt=float(d), steps=0)
    r = {'case': k, **r, 'pose_name': f'public{p}', 'set': {**kw, 'dt': float(d)}, 'pose': [float(z) for z in q], 'partial': r['steps'] < N}
    with open(out, 'a') as g: g.write(json.dumps([r]) + '\n')
    print(k, p, d, kw, r.get('error', ''), 'steps', r['steps'], 'of', N, 'seconds', r.get('seconds'), 'peak', r.get('peak_GB'), 'its', r.get('iters'), 'tres', r.get('transport_residual'), 'res', r.get('residual'), flush=True)
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('out'); a.add_argument('--case'); a.add_argument('--poses', default='0,1,2,3,4,5'); a.add_argument('--dt'); a.add_argument('--set', default=''); a.add_argument('--tag', default=''); a.add_argument('--budget', type=float, default=2900.); a.add_argument('--procs', type=int, default=1); a = a.parse_args(); kw = {x: float(y) for x, y in (z.split('=') for z in a.set.split(',') if z)}
    T = [(k, int(p), d, kw, a.tag, a.budget, a.out) for k in a.case.split(',') for d in a.dt.split(',') for p in a.poses.split(',')]
    if a.procs == 1: [one(t) for t in T]
    else:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(a.procs, maxtasksperchild=1) as P: P.map(one, T, chunksize=1)
