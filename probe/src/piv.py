"""python piv.py TASKS.json OUT.jsonl --part i/n --procs P: least pivot of the orthogonal factor of each task's own step matrix (spdshow.least)"""
import json, sys, os, importlib
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ.setdefault(_k, '1')
def one(t):
    import spdshow; m = importlib.import_module(t[0])
    try: l, u = spdshow.least(m.CASES[t[1]], tuple(t[3]), t[4]['dt']); return dict(case=t[1], pose_name=t[2], least=l, unknowns=u)
    except Exception as e: return dict(case=t[1], pose_name=t[2], error=repr(e))
if __name__ == '__main__':
    import multiprocessing as mp; a = sys.argv; i, n = map(int, a[a.index('--part') + 1].split('/')); T = json.load(open(a[1]))[i::n]; put = lambda r: (open(a[2], 'a').write(json.dumps(r) + '\n'), print(r, flush=True)); put(one(T[0]))
    with mp.get_context('spawn').Pool(int(a[a.index('--procs') + 1]), maxtasksperchild=4) as P:
        for r in P.imap_unordered(one, T[1:]): put(r)
