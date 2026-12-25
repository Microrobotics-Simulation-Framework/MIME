"""walk.py OUT CASE: live bytes (tracemalloc) of the unchanged `wet` arm by stage: at the end of a stage, the highest inside it, and the largest allocation sites at its end. No direct solve."""
import gc, json, os, sys, time, tracemalloc
import numpy as np
import cases, own
out, case = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
sys.argv = ['j2.py', out, case]
own.wrap()
os.environ['BODY_R'] = str(cases.radius(case))
s = open('j2.py').read()
assert s.count('\n\nmain()') == 1
g = dict(__name__='x')
exec(compile(s.replace('\n\nmain()', '\n'), 'j2.py', 'exec'), g)
import wslots
rows, t0 = [], time.time()
gc.collect()
tracemalloc.start()


def hook(name):
    gc.collect()
    y = tracemalloc.get_traced_memory()
    top = tracemalloc.take_snapshot().statistics('lineno')[:12]
    rows.append(dict(stage=name, live=y[0], peak=y[1], t=time.time() - t0, top=[('%s:%d' % (os.path.basename(q.traceback[0].filename), q.traceback[0].lineno), q.size, q.count) for q in top]))
    print('%-14s live %.3e peak %.3e ' % (name, y[0], y[1]) + ' '.join('%s=%.1f' % (k, v / 1e6) for k, v, _ in rows[-1]['top'][:8]), flush=True)
    json.dump(rows, open('%s/walk_%s.json' % (out, case.replace(':', '_')), 'w'))
    tracemalloc.reset_peak()


p0, m0 = wslots.Slots.patches, wslots.Slots.merge
def patches(s, l, v):
    p0(s, l, v); hook('patches %d' % l.K)
def merge(s, f, fm, v):
    r = m0(s, f, fm, v); hook('merge %d' % f.K); return r
wslots.Slots.patches, wslots.Slots.merge = patches, merge
Y = g['WDisc'](cases.make(case), 'wet'); hook('mesh')
Y.assemble(); hook('assembly')
P = g['FaceMap'](Y); hook('face map')
f, d, _, _ = g['loads'](Y, P)
S = g['Slots'](Y, 'long'); hook('last')
S.lv_M = None
for v in S.lv:
    v.M = [(m[0], None, m[2], m[3], None if m[4] is None else True) for m in v.M]
S.T0 = S.last_rows = S.rowid = S.rowblk = None
hook('dropped')
fn = g['nr'](f)
one = np.ones(6)
class Z(dict):
    pass
nr = g['nr']
tr = dict(DU=0.0, size=one, E=np.eye(6))
g['loop'](S, Y, P, f, d, 2, tr, fn); hook('loop')
print('n', Y.n, 'leaves', Y.nl, 'done %.0f s' % (time.time() - t0))
