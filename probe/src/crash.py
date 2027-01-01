"""crash.py: the meeting of two free discs at the harder density in the other program: what is singular, and where the memory goes"""
import sys, resource, json, numpy as np, step as st, free
inv = np.linalg.inv; step = st.Sim.step; gaps = free.gaps; k = [0]; mem = lambda: int(open('/proc/self/statm').read().split()[1])*4096/2**30
def inv2(a):
    try: return inv(a)
    except np.linalg.LinAlgError: print('SINGULAR', a.shape, a.tolist(), flush=True); raise
np.linalg.inv = inv2
def step2(s, *a, **b):
    k[0] += 1; r = None
    try: r = step(s, *a, **b); return r
    finally: print('  trial %d places %s dt %.5f ok %s memory now %.2f peak %.2f GiB' % (k[0], np.round(np.ravel(a[1]), 9).tolist(), a[0], r is not None, mem(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
st.Sim.step = step2; d = json.load(open('m3.json'))['M3']
try: free.run(d, d['rho']['HARD'], .05, .25, 2, .4, True, out='out/bl1.json')
except BaseException as e: print('END', type(e).__name__, str(e)[:600], flush=True)
