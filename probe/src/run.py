"""python run.py out task ..   tasks  flow:scene:mu:K:h  bare:scene:mu:K:h (control: truth may change volume, form may not)  plain:scene:J:h[:turned][:nostill]  sponge:scene:h:k:K:mu
 fresh:seed:i:h  (flow, plain and sponge of drawn scene i)"""
import sys, json, time
from scn import *; from sponge import sponge
import scn
TURN = [[1.75, 1.299], [1.299, 3.25]]                    # 4 : 1, turned 60 degrees
def do(t):
    a = t.split(':'); k = a[0]
    if k == 'flow': return [flow(a[1], float(a[2]), float(a[3]) or None, float(a[4]), fine=False)]
    if k == 'bare':
        w = Volume.wants; Volume.wants = lambda s: {}; r = flow(a[1], float(a[2]), float(a[3]), float(a[4]), fine=False); Volume.wants = w; return [r]
    if k == 'plain': return [plain(a[1], float(a[2]), float(a[3]), fine=False, mat=TURN if 'turned' in a else None, still=0 if 'nostill' in a else 1)]
    if k == 'sponge': return [sponge(a[1], *[float(z) for z in a[2:]])]
    if k == 'fresh':
        s = draw(int(a[1]), int(a[2])); h = float(a[3]); print(s); r = []
        for f in (lambda: flow(s, s['mu'], s['K'], h, fine=False), lambda: plain(s, s['J'], h, fine=False), lambda: sponge(s, h, s['k'], s['K'], s['mu'])):
            try: d = f(); d['scene'] = s; r.append(d)
            except Exception as e: r.append(dict(scene=s, h=h, fail=repr(e)[:200]))
        return r
out = open(sys.argv[1], 'a')
for t in sys.argv[2:]:
    q = time.time()
    for d in do(t): d.update(task=t, sec=round(time.time()-q)); print(json.dumps(d), flush=True); out.write(json.dumps(d)+'\n'); out.flush()
import resource; print('peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, 2))
