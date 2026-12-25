"""lpeak.py OUT CASE FORM [--traced] [--plant BYTES] [--settle 0] [--limit N]: one solver alone in its process, from the scene to its stop, no direct solve.
FORM lean; wet (unchanged store, loop and map); old (the solver before all repairs). Resident high-water mark over the imports, or live bytes (--traced)."""
import argparse, ctypes, gc, json, os, sys, time, tracemalloc
import numpy as np
import cases, own
ap = argparse.ArgumentParser()
A = ap.add_argument
A('out'), A('case'), A('form'), A('--traced', action='store_true'), A('--plant', type=float, default=0), A('--settle', type=int, default=1 << 18), A('--limit', type=int, default=40), A('--tag', default=''), A('--trim', type=int, default=0)
a = ap.parse_args()
own.wrap()
os.makedirs(a.out, exist_ok=True)
os.environ.setdefault('CUT', '1e-12')
os.environ['BODY_R'] = str(cases.radius(a.case))
if a.settle:
    c = ctypes.CDLL('libc.so.6')
    c.mallopt(-3, a.settle), c.mallopt(-1, a.settle)
if a.form == 'lean':
    import lean
    from facemap import FaceMap
elif a.form == 'wet':
    sys.argv = ['core.py', a.out, a.case]
    import core
else:
    import slots, scipy.sparse.linalg
    from disc import Disc; from levels import Solver; from loop import Sys, block_cg


def st(k):
    return next(int(t.split()[1]) * 1024 for t in open('/proc/self/status') if t.startswith(k))


def vm():
    return st('VmRSS'), st('VmHWM')


base, t0, log, keep = st('VmRSS'), time.time(), [], []
if a.traced:
    tracemalloc.start()


def hook(name):
    if a.trim and any(name.startswith(q) for q in ('assembly', 'transfers', 'merge', 'last')):
        x = st('VmRSS'); ctypes.CDLL('libc.so.6').malloc_trim(0); print(name, 'trim', x - base, st('VmRSS') - base)
    if a.traced:
        y = tracemalloc.get_traced_memory(); tracemalloc.reset_peak()
    else:
        y = vm(); open('/proc/self/clear_refs', 'w').write('5'); y = y[0] - base, y[1] - base
    log.append((name, y[0], y[1], round(time.time() - t0, 1)))


hit = None
hook('start')
rig = cases.make(a.case)
if a.plant:
    keep.append(np.ones(int(a.plant) // 8))
if a.form == 'lean':
    Y = lean.LDisc(rig); hook('mesh')
    Y.assemble(); hook('assembly')
    P = lean.face_map(Y, FaceMap); hook('face map')
    d = P.fo.route(Y.net)[0], Y.gm
    S = lean.LSlots(Y, hook)
    if a.traced:
        top = [(os.path.basename(q.traceback[0].filename) + ':%d' % q.traceback[0].lineno, q.size, q.count) for q in tracemalloc.take_snapshot().statistics('lineno')[:15]]
    gc.collect(); hook('set-up')
    U, H, hit = lean.loop(S, Y, P, Y.load, d, a.limit, D0=Y.D0, hook=hook)
elif a.form == 'wet':
    Y = core.WDisc(rig, 'wet'); Y.assemble(); hook('assembly'); P = core.FaceMap(Y); f, d, _, _ = core.loads(Y, P)
    S = core.Slots(Y, 'long')
    for v in S.lv:
        v.M = [(m[0], None, m[2], m[3], None if m[4] is None else True) for m in v.M]
    S.T0 = S.last_rows = S.rowid = S.rowblk = None
    hook('set-up')
    U, H, hit, _ = core.loop(S, Y, P, f, d, a.limit, dict(DU=0., size=np.ones(6), E=np.eye(6)), core.nr(f), 0)
else:
    dc = Disc(rig); dc.assemble(); hook('assembly'); sv = Solver(dc, lambda *x: None); hook('set-up')
    _, _, H = block_cg(Sys(sv), dc.F, dc.G, limit=12, keep=False)
hook('end')
pk = max(x[2] for x in log)
o = dict(case=a.case, form=a.form, traced=a.traced, plant=a.plant, settle=a.settle, base=base, peak=pk, whole=pk + base, at=max(log, key=lambda x: x[2])[0], steps=hit, ran=len(H), log=log, t=time.time() - t0)
if a.traced and a.form == 'lean':
    o['top'] = top
json.dump(o, open('%s/pk_%s_%s_%s%s.json' % (a.out, a.case.replace(':', '_'), a.form, 'live' if a.traced else 'res', a.tag), 'w'))
print('%-12s %-4s %-4s base %.3e peak %.4e at %s steps %s  %.0f s' % (a.case, a.form, 'live' if a.traced else 'res', base, pk, o['at'], hit, o['t']))
if a.form == 'lean':
    print('  ' + '; '.join('%s %.2e %.2e' % x[:3] for x in log), flush=True)
