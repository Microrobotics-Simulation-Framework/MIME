"""mkrest.py: turns R10MX2's scene poses into this program's places (made once, local)"""
import sys, json, numpy as np; sys.path[:0] = [sys.argv[1]]
import outl, scene
def conv(name, p):
    o = []
    for s in outl.body(name, p):
        a, b = outl.ends(s); o.append([*a, *b, 0. if s[0] == 'L' else (s[4]-s[3])/2, 0])
    if len(o) == 1: return [[*outl.ends(('A', s[1], s[2], 0, np.pi))[0], *outl.ends(('A', s[1], s[2], 0, np.pi))[1], np.pi/2, 0], [*outl.ends(('A', s[1], s[2], 0, np.pi))[1], *outl.ends(('A', s[1], s[2], 0, np.pi))[0], np.pi/2, 0]]
    return o
R = json.load(open('rest_ref.json'))
for z in R:
    b, p, ang, on, ang2, p2, gap, a, dx = z['k']; o = dict(b=b, p=p, ang=ang, gap=gap, dx=dx)
    if on: o.update(on=on, ang2=ang2, p2=p2)
    sc = scene.scene({k: v for k, v in o.items()}); z['q'] = [[*map(float, q[2]), float(q[1])] for q in sc['pose']]; z['rows'] = [conv(b, p)]+([conv(on, p2)] if on else [])
json.dump(R, open('rest_ref.json', 'w'))
