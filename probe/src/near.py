import vel
from vel import Vel
def Vc():
    """my trial: every cell cut along the body's strips whether the body is in it or not; the sum of the volume rows dropped"""
    vel.OPT.update(always=True, sum='drop'); return Vel()
def Va(): vel.OPT.update(always=True); return Vel()
FORMS = dict(V=Vel, Vc=Vc, Va=Va)
