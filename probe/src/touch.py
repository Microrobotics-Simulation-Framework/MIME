"""Bodies closing up: joint rigid motion as the gap g goes to nothing, against the union as ONE solid.
python touch.py out.json case g h kind norm pose / ...   g = 0: the union"""
import sys, json, time, numpy as np
from geom import Scene, Solid, rect
from scenes import D, wall
from run1 import POSE
from form import Form, resist, back
from present import Present


def make(case, g):
    c = np.array([4.5, 3.]); B = lambda q, b=0, **k: Solid(q, body=b, **k)
    if case == 'faces':       # two boxes, whole faces meet
        a, b = rect(2.9, 2.2, 4.5, 3.8), rect(4.5 + g, 2.2, 6.1 + g, 3.8); s = [B([a]), B([b], 1)] if g else [B([rect(2.9, 2.2, 6.1, 3.8)])]
    elif case == 'discs':     # two discs, a point contact
        d, e = (3.5, 3., 1.), (5.5 + g, 3., 1.); s = [B([], circ=[d]), B([], 1, circ=[e])] if g else [B([], circ=[d, e])]
    elif case == 'ring':      # three discs shut a pocket
        s3 = 2 + g; p = [(3.5, 2., 1.), (3.5 + s3, 2., 1.), (3.5 + s3 / 2, 2 + s3 * 3 ** .5 / 2, 1.)]; s = [B([], i, circ=[q]) for i, q in enumerate(p)] if g else [B([], circ=p)]
    elif case == 'tip':       # a corner on a face
        t = np.array([[4.5 + g, 3.], [6.1 + g, 2.], [6.1 + g, 4.]]); a = rect(2.9, 2.2, 4.5, 3.8); s = [B([a]), B([t], 1)] if g else [B([a, t])]
    return Scene(D, [wall()] + s, [c] * max(1, sum(1 for _ in s)))


if __name__ == '__main__':
    f = open(sys.argv[1], 'a')
    for c in ' '.join(sys.argv[2:]).split('/'):
        case, g, h, kind, norm, pose = c.split(); g, h = float(g), float(h); ang, sh = POSE[pose]; t = time.time()
        try:
            sc = make(case, g).placed(ang, sh); i = {}
            if kind == 'P': R = Present(sc, h).build(8).resist()
            else: R = resist(Form(sc, h, 2, kind=kind, norm=bool(int(norm))).build(8), i)
            m = len(R) // 3; J = np.tile(np.eye(3), (m, 1)); r = dict(case=case, g=g, h=h, kind=kind, norm=int(norm), pose=pose, joint=back(J.T @ R @ J, ang).tolist(), top=float(np.diag(R).max()), res=i.get('res'))
        except Exception as e: r = dict(case=c, error=repr(e)[:200])
        r['t'] = round(time.time() - t, 1); f.write(json.dumps(r, default=float) + '\n'); f.flush(); print({k: v for k, v in r.items() if k != 'joint'}, np.diag(r['joint']) if 'joint' in r else '', flush=True)
