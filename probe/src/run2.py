"""python run2.py conv SHAPE NPOSE SEED | python run2.py align SHAPE LEVEL"""
import sys, json, math
import numpy as np
import cv
import cvb
import run
from run import check
if sys.argv[-1] == 'b':
    cv = cvb; run.cv = cvb; sys.argv.pop()
elif sys.argv[-1] == 'c':
    import cvc
    cv = cvc; run.cv = cvc; sys.argv.pop()

mode, shape = sys.argv[1], sys.argv[2]
if mode == 'conv':
    npose, seed = int(sys.argv[3]), int(sys.argv[4])
    rng = np.random.default_rng(seed)
    lv = (0, 1, 2) if shape == 'torus' else (1, 2, 3, 4)
    bodies = {l: cv.make_body(shape, l) for l in lv}
    flatb = cv.make_body(shape, lv[-2], flat=True)
    for ip in range(npose):
        Rm, tr = cv.rand_pose(rng)
        V = {l: check(cv.cut(bodies[l], Rm, tr, 12))['V'] for l in lv}
        Vf = check(cv.cut(flatb, Rm, tr, 12))['V']
        ref = V[lv[-1]]
        cells = set(ref)
        for l in lv[:-1]:
            cells |= set(V[l])
        out = dict(pose=ip)
        for l in lv[:-1]:
            d = [abs(V[l].get(c, 0.0) - ref.get(c, 0.0)) for c in cells]
            out['L%d' % l] = [max(d), float(np.median([x for x in d if x > 0] or [0.0]))]
        d = [abs(Vf.get(c, 0.0) - ref.get(c, 0.0)) for c in cells]
        out['flat_L%d' % lv[-2]] = [max(d), float(np.median([x for x in d if x > 0] or [0.0]))]
        print(json.dumps(out), flush=True)
elif mode == 'align':
    level = int(sys.argv[3])
    body = cv.make_body(shape, level)
    bv = cv.body_volume(body, body['verts'], body['mids'])
    Rm = np.eye(3)
    for name, tr in (('origin', (0.0, 0.0, 0.0)), ('half', (0.5, 0.5, 0.5)), ('x_int', (0.0, 0.37, 0.61)), ('top_on_plane', (0.5, 0.0, 0.0))):
        tr = np.array(tr)
        near = check(cv.cut(body, Rm, tr + np.array([1.3e-9, 0.7e-9, 1.9e-9]), 12))
        for sh in (0.0, 1e-15, 1e-14, 1e-13, 1e-12, 1e-10, 1e-6):
            res = cv.cut(body, Rm, tr + sh * np.array([1.3, 0.7, 1.9]), 12)
            ch = check(res)
            cells = set(ch['V']) | set(near['V'])
            d = [abs(ch['V'].get(c, 0.0) - near['V'].get(c, 0.0)) for c in cells]
            print(json.dumps(dict(case=name, shift=sh, closure=max(ch['c1'], ch['cm'], ch['cv']), vmin=ch['vmin'], fmin=ch['fmin'],
                                  tot=abs(sum(ch['V'].values()) - bv), worst_dV=max(d), ncut=ch['ncut'], bad=res['stat']['bad'])), flush=True)
