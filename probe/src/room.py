"""which room widths (in the coarsest cells) the rule for the tile planes can serve: a plain box of cells, one group a cell and one a face"""
import numpy as np, plan, types, itertools
from boxrig import BoxRig
for w in ((6,10,10),(7,10,10),(8,10,10),(8,8,8),(18,10,10),(19,10,10),(24,10,10)):
    cen=np.array(list(itertools.product(*[np.arange(q)-q//2+.5 for q in w]))); at={tuple(c):i for i,c in enumerate(cen.tolist())}; gs=[np.array([i]) for i in range(len(cen))]+[np.array([i,at[tuple(c+d)]]) for i,c in enumerate(cen) for d in np.eye(3) if tuple(c+d) in at]
    s=types.SimpleNamespace(gs=gs,n=len(gs),dc=types.SimpleNamespace(sp=types.SimpleNamespace(g=[types.SimpleNamespace(n=1) for _ in gs]),leaves=[types.SimpleNamespace(vol=1.,h=1.) for _ in cen])); g=BoxRig([],0,None,1.)
    try: print(w, plan.choose(s,g,cen), s.asked)
    except Exception as e: print(w, type(e).__name__, e)
