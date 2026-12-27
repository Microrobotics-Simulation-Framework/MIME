"""Diagnosis only: boxes of other sizes through the unchanged code. python other.py carry|glued <their arguments>"""
import sys

import scenes

for k, room, half, c in (("cubea", (12.0, 8.0, 8.0), (2.0, 2.0, 2.0), (4.4, 4.07, 3.9)), ("longb", (10.0, 6.0, 6.0), (2.0, 0.8, 0.6), (4.4, 3.07, 2.9)),
                         ("widec", (8.0, 8.0, 8.0), (1.0, 2.0, 2.0), (2.4, 4.07, 3.9)), ("oddd", (8.0, 6.0, 6.0), (1.25, 0.8, 0.6), (2.15, 3.07, 2.9))):
    scenes.BASE[k] = dict(room=dict(kind="box", lo=(0.0, 0.0, 0.0), hi=room), body=dict(kind="box", half=half),
                          path=dict(c0=c, d=(1.0, 0.0, 0.0), tilt=((0, 0, 1), 0.0), spin=(0, 0, 0)))
mode = sys.argv.pop(1)
if mode == "carry":
    import carry
    carry.main()
else:
    import glued  # noqa: F401
