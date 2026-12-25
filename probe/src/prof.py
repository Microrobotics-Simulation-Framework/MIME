"""prof.py: peak traced memory above the assembled system, by step of the set-up and level (drv.py --mode new with a meter round each step)."""
import sys, json, runpy, tracemalloc, loc, mg, poses, light, casesl, sysb, mot
log = []
def meter(nm):
    f = getattr(loc.MGL, nm)
    def g(s, l, *q, **k):
        K = int(l.M.K); a = tracemalloc.get_traced_memory()[0]; tracemalloc.reset_peak(); r = f(s, l, *q, **k); b = tracemalloc.get_traced_memory(); log.append([nm, K, a, b[1], b[0]]); return r
    setattr(loc.MGL, nm, g)
for nm in ('stars', 'merge', 'last'): meter(nm)
f0 = loc.Loc.push
def push(s, l, n): a = tracemalloc.get_traced_memory(); tracemalloc.reset_peak(); f0(s, l, n); b = tracemalloc.get_traced_memory(); log.append(['push', int(l.M.K), a[0], b[1], b[0], a[1]])
loc.Loc.push = push; out = sys.argv[sys.argv.index('--out') + 1]; sys.argv = ['drv.py'] + sys.argv[1:]; g = runpy.run_path('drv.py', run_name='__main__')
r = g['res']; r['case'] += 'p'; r['prof'] = [[x[0], x[1]] + [y - g['base'] for y in x[2:]] for x in log]; json.dump(r, open(out, 'w'), indent=0); print(r['prof'])
