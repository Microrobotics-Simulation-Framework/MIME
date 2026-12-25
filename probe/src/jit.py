"""jit.py OUT CASE [--limit N]: stops of both arms, loads as they are and seven times off in the last bit; no direct solve"""
import argparse, json, os, sys
import numpy as np
import cases, mine
ap = argparse.ArgumentParser(); ap.add_argument('out'), ap.add_argument('case'), ap.add_argument('--limit', type=int, default=60); a = ap.parse_args(); mine.wrap(); os.makedirs(a.out, exist_ok=True)
sys.argv = ['core.py', a.out, a.case]; os.environ['CUT'] = '1e-12'; os.environ['BODY_R'] = str(cases.radius(a.case))
import core, lean
from core import WDisc, Slots, FaceMap, nr
Y = WDisc(cases.make(a.case), 'wet'); Y.assemble(); P = FaceMap(Y); f, d, _, _ = core.loads(Y, P); S = Slots(Y, 'long'); Yn = lean.LDisc(cases.make(a.case)); Yn.assemble(); Pn = lean.face_map(Yn, FaceMap); Sn = lean.LSlots(Yn)
for v in S.lv: v.M = [(m[0], None, m[2], m[3], None if m[4] is None else True) for m in v.M]
r = np.random.default_rng(19); e = lambda x: x * (1 + 2.2e-16 * r.choice([-1., 1.], x.shape)); o = dict(case=a.case, wet=[], new=[])
for t in range(8):
    g, h = (f, d) if t == 0 else (e(f), (e(d[0]), e(d[1])))
    _, H, k, _ = core.loop(S, Y, P, g, h, a.limit, dict(DU=0., size=np.ones(6), E=np.eye(6)), nr(f), 0); o['wet'].append(k)
    _, H, k = lean.loop(Sn, Yn, Pn, g, h, a.limit, nr(f), 0); o['new'].append(k); print(o, flush=True); json.dump(o, open('%s/jit_%s.json' % (a.out, a.case.replace(':', '_')), 'w'))
