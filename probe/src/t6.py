from con import *
import mine
from crack import tears
for t in sys.argv[1:]:
    r=build(t,1.,{}); 
    for q in (1.4,.9):
        M=mine.mesh(r.W,[F(q) for F in r.films],[(*p,s) for p,s in r.crit],ROOM,q,2); p,e,l=M; print(t,q,tears(M),len(e),'unused nodes',len(p)-len(np.unique(e)),'min area %.1e'%mine._ar(p[e]).min(),flush=True)
