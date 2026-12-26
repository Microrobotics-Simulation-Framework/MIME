"""unknowns and stored numbers of both frozen forms in an 8 x 8 room of m x m rigid discs"""
import sys,iface,present,zpot
for m in map(int,sys.argv[1].split(",")):
    L=2.6*m; so=[iface.disc(((i+.5)*2.6+.03,(j+.5)*2.6-.02),1.05) for i in range(m) for j in range(m)]; sc=iface.scene("s","g",iface.wall(iface.rect(0,0,L,L)),so,[dict(v=[0,0,0.]) for _ in so],rho=0.)
    for h in map(float,sys.argv[2].split(",")):
        for nm,f in (("P",present),("Z",zpot)):
            r=f.rest(sc,h); print("COUNT",nm,"bodies",m*m,"cell",h,{k:r.get(k) for k in ("unknowns","matrix","solver","fill","cells")},"a cell %.1f %.0f"%(r["unknowns"]*h*h/L**2,r["matrix"]*h*h/L**2),flush=True)
