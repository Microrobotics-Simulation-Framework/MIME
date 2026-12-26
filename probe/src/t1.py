"""scene 1. t1.py h 'mu,..' 'gap,..' 'out/ins/opt ..'"""
import sys, time
from soft import *
import ref, functools
@functools.lru_cache(None)
def truth(g, mu): P, tag = ref.tensor([2.1, 5.1], [g, g+.2], [(2.1, g, 5.1, g+.2)], min(.02, g/3)); return ref.solve(P, tag, (1, mu), ref.loads((3.6, g+.1), 1.5))['P']
def err(A, R):
    """% too stiff for each load, and lowest/highest of any mixture"""
    from scipy.linalg import eigh; l = eigh(A, R)[0]; return np.r_[100*(np.diag(R)/np.diag(A)-1), 100*(1/l[-1]-1), 100*(1/l[0]-1)]
if __name__ == '__main__':
    h = float(sys.argv[1])
    for arm in sys.argv[4:]:
        o, i, *op = arm.split('/')
        Loop.half = 'sq' not in op
        for mu in map(float, sys.argv[2].split(',')):
            for g in map(float, sys.argv[3].split(',')):
                t = time.time(); kv = dict(x.split('=') for x in op if '=' in x); b = sheet(2.1, g, 3., .2, mu, float(kv.get('d', h/2)), e=float(kv.get('e', 0))); b = b.rigid() if 'tied' in op else b; F = Form([b], h, out=o, ins=i, shared='shared' in op, face='face' in op, see='see' in op, nq=12 if 'nq12' in op else 8, lo=float(kv.get('lo', 1)), hi=float(kv.get('hi', 2)), ng=int(kv.get('ng', 5))); A = F.solve(ref.loads((3.6, g+.1), 1.5)); R = truth(g, mu)
                if 'tied' in op: A, R = A[:2, :2], R[:2, :2]
                print(arm, 'h', h, 'mu', mu, 'gap', g, '|', *('%.1f' % x for x in err(A, R)), '| unk %d rows %d least %.0e drop %d pts %d %.0fs' % (F.unk, F.nrow, F.least, F.dropped, F.npt, time.time()-t), flush=True)
