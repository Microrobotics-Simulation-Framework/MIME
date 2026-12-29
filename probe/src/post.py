"""python post.py OUT key=val,.. scene ..: the form with eight marks (its own files unchanged; att.py with the grading over an edge mended), the post made as in films.py"""
import sys, json, att, numpy as np
from att import *
b0 = att.build
def build(t, o, q=1.):
    k, *a = t.split(':')
    if k != 'post': return b0(t, o, q)
    g, mu, off = a[0], float(a[1]), float(a[2]); bx = att.boxshape; att.boxshape = lambda A, B: bx(.3, 1.) if A == 1.2 else bx(A, B)
    try: f = b0(f'duo:{g}:{mu}:1e6:{.13+off}', o, q)
    finally: att.boxshape = bx
    g = float(g); x0, x1 = 4.23+off-.15, 4.23+off+.15; e = .3*g*q; x = grade(x0, x1, [(x0, e), (x1, e)], .1*q); f.films = [(np.c_[x, 0*x+2.9], np.c_[x, 0*x+2.9+g])]; f.crit = [(*z, .3*g) for y in (2.9, 2.9+g) for z in ((x0, y), (x1, y))]+[(*p, .012) for P in f.W for p in P if len(P) < 9]; f.pair = [(0, 1, (4.23+off, 2.9), 0.)]; f.name = t
    A, B = f.films[0]; n = len(A); f.jp = [(A[n//2], B[n//2])]; c = A[:, 0]-A[0, 0]; at = lambda z: abs(c-z).argmin(); i, j = at(.25*c[-1]), at(.75*c[-1]); f.cols = [((A[i], B[i]), (A[j], B[j]), c[j]-c[i])]; return f
att.build = build
if __name__ == '__main__':
    for t in sys.argv[3:]:
        try: d = att.run(t, dict(z.split('=') for z in sys.argv[2].split(',') if z != '-'))
        except Exception as e: import traceback; traceback.print_exc(); d = dict(task=t, fail=repr(e)[:200])
        print(t, d.get('err'), d.get('mix'), d.get('fail')); open(sys.argv[1], 'a').write(json.dumps(d)+'\n')
