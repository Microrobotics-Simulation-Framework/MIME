import sys; sys.path.insert(0,'r8tst'); import form3 as f3, numpy as np; from scene3 import Scene3
import sys as y; S=Scene3("r8tst/scenes3/%s.json"%y.argv[1]); D=None
for o in (dict(),dict(prec=1,plift=1e-5)):
    try:
        r=f3.solve(S,1.,hb=1.,ng=2,**o); P=np.diag(r['P']); D=P if D is None else D; print(o,r['n'],r['steps'],(P/D-1).round(9),flush=True)
    except Exception as e: import traceback; traceback.print_exc()
