"""unknowns and points without solving. count.py key=val,... scene ..."""
from films import *
o0 = dict(z.split('=') for z in sys.argv[1].split(','))
for t in sys.argv[2:]:
    for k in ('.333', '.1', '.0333'):
        o = dict(o0, k=k)
        try:
            with finer(o): r = make(t, o); x, w, lab = points(r, o)
            print('%-44s k %-6s own %s other %d depth %s features %s points %d' % (t, k, [b.nt+b.nq+b.nx for b in r.b], (~r.sc.dead_).sum()-sum(b.nt+b.nq+b.nx for b in r.b), [len(b.fine) for b in r.b], [len(z) for z in r.F], len(x)), [[round(l, 7) for _, l in z] for z in r.F] if k == '.1' else '', flush=True)
        except Exception as e: import traceback; traceback.print_exc()
