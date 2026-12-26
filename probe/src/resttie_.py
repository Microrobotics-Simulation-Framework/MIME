"""one resistance with a named way of joining"""
import time, traceback, numpy as np, presentx as px
from var import setv
def one(bare, h, off, v):
    setv(v); t = time.time()
    try: r = px.rest(bare, h=h, off=tuple(np.array(off)*h)); return dict(R=r['R'], young=r['marks']['young'], nyoung=r['marks']['nyoung'], warn=r['warn'], sec=time.time()-t)
    except Exception: return dict(error=traceback.format_exc()[-500:])
