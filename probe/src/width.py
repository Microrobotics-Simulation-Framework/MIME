"""python width.py FORM h X [offx,offy]   two bodies meeting at one corner point, moved X past it: loads one at a time and mixtures against the reference"""
import sys, numpy as np, scs, mref, importlib
from t_conv import worst
def main():
    f, h, x = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); off = tuple(map(float, sys.argv[4].split(','))) if len(sys.argv) > 4 else (.37, .21)
    real = np.arange
    r = scs.paths; import re, inspect
    src = inspect.getsource(scs.paths); src = re.sub(r"    s = np\.r_\[.*?\]\s*#.*\n", "    s = np.array([.5+%r])\n" % x, src); assert '.5+' in src
    exec(compile(src, 'p', 'exec'), scs.__dict__); sc = scs.paths(1798468177)[sys.argv[5] if len(sys.argv) > 5 else 'slide_ss'][0]
    b = mref.Ref(sc, .35)
    if f == 'truth':
        import two; t = two.Two(sc, .5) if hasattr(two, 'Two') else None; print('TRUTH', x, 'tri', len(mref.mesh(sc, .35)[1]), np.round(np.diag(b.Pm), 5).tolist(), 'coarser', np.round(np.diag(mref.Ref(sc, .7).Pm), 5).tolist(), flush=True); return
    r = importlib.import_module(f).solve(sc, h=h, off=off); w = worst(np.asarray(r.P), b.Pm)
    print('RES', f, h, x, off, 'single', np.round(100*(np.diag(r.P)/np.diag(b.Pm)-1), 2).tolist(), 'mix', np.round([100*w.min(), 100*w.max()], 2).tolist(), 'P', np.round(np.diag(r.P), 5).tolist(), 'T', np.round(np.diag(b.Pm), 5).tolist(), 'warn', bool(r.warn), 'mark', r.mark, flush=True)
if __name__ == '__main__': main()
