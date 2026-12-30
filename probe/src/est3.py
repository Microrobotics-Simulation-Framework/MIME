"""sizes without a solve: unknowns, points, numbers of the matrix (upper half), GiB of matrix while it is copied"""
import sys; sys.path.insert(0, 'r8tst'); import form3 as f3; from scene3 import Scene3
R = [('ball3', {}), ('box3', {}), ('tilt3', {}), ('floor3', {}), ('floor3-tilt', {}), ('ball3-100', {}), ('box3-100', {}), ('box3-100', dict(bmin=.125)), ('box3-100', dict(bmin=.0625)), ('box3-100', dict(bmin=.0224)), ('block-100-0.35-0', {}), ('press-100-0.1-0', {}), ('press-100-0.03-0', {}), ('press-100-0.03-0', dict(gap=0)), ('sheet-100-0.1-3.0-None-0', {}), ('sheet-100-0.1-3.0-0.1-0', {}), ('sheet-100-0.1-3.0-0.1-0', dict(gap=0)), ('sheet-100-0.1-3.0-0.1-0', dict(gap=0, bend=0))]
for n, o in R:
    for c in (1., 2/3):
        try: F = f3.Form(Scene3('r8tst/scenes3/%s.json' % n), c, **o); q = f3.build(F, True); print('%-26s %.2f %-14s unknowns %7d (room %d, body places %s, families %s, levels %s) points %8d matrix %5.0f M numbers, %.1f GiB' % (n, c, o or '', 3*F.nr+sum(b.np*(3*b.nf-2*b.gauge) for b in F.b), 3*F.nr, [b.np for b in F.b], [b.nf for b in F.b], [len(b.lat) for b in F.b], F.pts, q*9/1e6, q*9*20/2**30), flush=True); F = None
        except Exception as e: print(n, c, o, repr(e)[:200], flush=True)
