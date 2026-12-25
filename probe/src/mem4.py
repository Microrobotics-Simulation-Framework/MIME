"""mem4.py OUT CASE none|THETA,RINGS,SHARE [--live] [--hold B]: the small-memory solver alone in its process from the scene to its stop, with or without the coarse part. Resident high-water mark over the imports; --live: bytes alive (highest, and kept at the end of the set-up). Films at rest have no drag: six random forces."""
import argparse, gc, json, os, sys, time, tracemalloc
import numpy as np
ap = argparse.ArgumentParser(); A = ap.add_argument
A('out'), A('case'), A('arm'), A('--live', action='store_true'), A('--hold', type=float, default=0), A('--tag', default=''), A('--limit', type=int, default=130)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
import scenes4; scenes4.setup(a.case); TH = a.case.startswith('th:')
import lean, lsoft, loop4, scipy.sparse.linalg, scipy.linalg
from facemap import FaceMap
if a.case[:6] in ('th:cap', 'th:rod'): import capsule


def st(k): return next(int(t.split()[1]) * 1024 for t in open('/proc/self/status') if t.startswith(k))


gc.collect(); base, mark = st('VmRSS'), {}
if a.live: tracemalloc.start()
def at(name):
    mark[name] = tracemalloc.get_traced_memory() if a.live else (st('VmRSS') - base, st('VmHWM') - base)
    mark[name] += (time.process_time(),)


rig = scenes4.make(a.case); hold = np.ones(int(a.hold) // 8) if a.hold else None
Y = lean.LDisc(rig); Y.assemble(); P = lean.face_map(Y, FaceMap); nl = Y.nl; at('leaves')
if TH: Y.load[...] = np.random.default_rng(5).standard_normal((Y.n, 6)) * np.sqrt(Y.kd)[:, None]; d = np.zeros((len(Y.pi), 6)), np.zeros((3 * nl, 6))
else: d = P.fo.route(Y.net)[0], Y.gm
b = None
if a.arm != 'none':
    E = []
    for q in Y.plan: E.append(q[2] if not E else (E[-1] @ q[2]).tocsr())
    b = lsoft.Soft(Y, P, E, float(a.arm.split(',')[0]), int(a.arm.split(',')[1]), float(a.arm.split(',')[2])); del E; lean.tidy()
at('soft'); S = lean.LSlots(Y); lean.tidy(); at('set-up')
if b is not None and b.m: S.cycle = lsoft.around(S, P, b)
_, H, hit, _ = loop4.loop4(S, Y, P, Y.load, d, a.limit, D0=Y.D0); at('end')
o = dict(case=a.case, arm=a.arm, leaves=nl, live=a.live, hold=a.hold, tag=a.tag, base=base, marks=mark, kept=mark['set-up'][0], peak=mark['end'][1], stop=hit, ran=len(H) - 1, soft=b.bytes() if b else 0, st=b.st if b else {})
json.dump(o, open('%s/mem_%s_%s_%s%s.json' % (a.out, a.case.replace(':', '_'), a.arm.replace(',', '_'), 'live' if a.live else 'res', a.tag), 'w')); print(json.dumps(o), flush=True)
