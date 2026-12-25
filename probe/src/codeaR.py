"""second code with one more degree in every function of a cell but the first (its code keeps powers up to 2)"""
import zpot_space as p, zpot
p.OPT['set'] = 'b2 bX2 bY2 bT1 g1 gX1 gY1 w1 k1 kX1 kY1 kT1 kTX1 kTY1 q1 qX1 qY1'
def rest(sc, h=1., off=(0., 0.), t=0., pts=None):
    r = zpot.rest(sc, h=h, off=off, t=t, pts=pts, count=False); return r
