"""Scenes and lattices of this seat. Boxes A, B drawn by draw(): seeds 812301, 812302."""
import numpy as np
from scipy.spatial.transform import Rotation as Ro
HALFTURN = np.array([[-1, 2, 2], [2, -1, 2], [2, 2, -1]]) / 3.        # half a turn about the body's space diagonal: every side's normal has cosines 1/3, 2/3, 2/3
TINY = dict(kind='box', lo=(0., 0., 0.), hi=(5., 4., 4.))


def draw(seed):
    g = np.random.default_rng(seed)
    while True:
        h = g.integers(10, 25, 3) / 20
        if h.max() / h.min() > 1.5 and np.hypot(h[0], h[1]) < 1.45 and np.ptp(np.sort(h)[1:]) > .09 and np.sort(h)[1] - h.min() > .09:
            break
    d = g.normal(size=3)
    d /= np.linalg.norm(d)
    a, w = float(np.round(g.uniform(-45, 45), 1)), float(g.choice([-1., 1.]))
    c = np.array([2.5, 2., 2.]) - .15 * d + g.uniform(-.05, .05, 3)
    return dict(half=tuple(h.tolist()), d=np.round(d, 4), c0=np.round(c, 3), a=a, w=w)


def scenes_():
    o = {}
    for n, s in (("trnA", 812301), ("trnB", 812302)):
        q = draw(s)
        o[n] = dict(room=TINY, body=dict(kind='box', half=q["half"]), path=dict(c0=tuple(q["c0"]), d=tuple(q["d"]), tilt=((0, 0, 1), q["a"]), spin=(0, 0, q["w"])))
    b = dict(kind='box', half=(1., .8, .6))
    o["trnfloor"] = dict(room=TINY, body=b, path=dict(c0=(1.9, 2.07, .7), d=(1., 0., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0)))
    o["trnrod"] = dict(room=TINY, body=dict(kind='box', half=(.3, .3, 1.2)), path=dict(c0=(2.53, 2.07, 1.9), d=(0., 0., 0.), tilt=((0, 0, 1), -20.), spin=(0, 0, 1.)))        # rod upright, rolling about its own long axis
    return o


if __name__ == "__main__":
    for k, v in scenes_().items():
        print(k, v["body"], v["path"])
