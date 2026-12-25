"""whole-body volume and distance of the replaced body by level, curved and flat"""
import sys, json
import cv
shape = sys.argv[1]
for flat in (False, True):
    for level in ((0, 1, 2, 3) if shape == 'torus' else (1, 2, 3, 4, 5)):
        b = cv.make_body(shape, level, flat)
        v = cv.body_volume(b, b['verts'], b['mids'])
        print(json.dumps(dict(shape=shape, flat=flat, level=level, tris=len(b['tris']), volerr=v / b['vol'] - 1, dist=cv.body_dist(b))), flush=True)
