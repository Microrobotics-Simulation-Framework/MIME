"""the same narrow scenes with the integration boxes also halved towards the room's own corners (for diagnosis only)"""
import inspect
from pt2 import *
import pq
src = inspect.getsource(pq.allpoints); new = src.replace('if not b.outer: co.append', 'if True: co.append').replace("np.full(len(b.V), min(b.t*.01, rcap))", "np.full(len(b.V), min(b.t*.01, rcap) if not b.outer else 1e-3)"); assert new != src and 'else 1e-3' in new
ns = dict(pq.__dict__); exec(new, ns); one.allpoints = ns['allpoints']
def go(k):
    kind, b, s, M, _, o = scene(k); R, I = refs(b, (.4,))[0]
    for ng in (5, 7, 9, 14): out(test='room', k=k, kind=kind, ng=ng, form='all', **one_(b, s, M, o, R, I, 'all', ng))
    out(test='room', k=k, kind=kind, ng=9, form='pres', **one_(b, s, M, o, R, I, 'pres', 9))
if __name__ == '__main__':
    for x in sys.argv[2:]:
        try: go(int(x)) if sys.argv[1] == 'scenes' else deep(float(x))
        except Exception: out(arg=x, bad=traceback.format_exc()[-300:])
