"""stripped coat on the small REST scenes: outline reversed, discs overlapped, half through the wall; memory capped, each with a time limit"""
import sys, resource, numpy as np
resource.setrlimit(resource.RLIMIT_AS, (int(3e9),)*2)
import scene9, silent, formstr as M
def stop(*a): raise TimeoutError('over the time limit')
w = sys.argv[1]
S = scene9.one('pair' if w == 'pair' else 'sweep-disc-x', 0., 'REST'); T = dict(rev=silent.rev, far=silent.far, pair=silent.twin, clean=lambda s: s)[w](S)
def run(s):
    r = M.solve(s); return np.diag(r['P']), r['warn'], r['n'], r['pts']
a = run(S); print('clean', a, flush=True)
try: b = run(T); print(w, b, 'off by %.3g %%' % (100*abs(b[0]/a[0]-1).max()))
except BaseException as e: print(w, 'STOPS', type(e).__name__, str(e)[:120])
