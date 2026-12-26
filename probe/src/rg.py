"""rigid disc of radius 1 in an 8 x 8 room, resistance to approach and to sliding: both frozen forms; and stored numbers"""
import sys, iface, present, zpot
def sc(x,g): return iface.scene("s","g",iface.wall(iface.rect(0,0,8,8)),[iface.disc((x,1+g),1.)],[dict(v=[0,0,0.])],rho=0.)
if __name__=="__main__":
    for g in map(float,sys.argv[1].split(",")):
        for h in map(float,sys.argv[2].split(",")):
            for nm,m in (("P",present),("Z",zpot)):
                r=m.rest(sc(4.3,g),h); print(nm,g,h,"approach %.8e along %.8e"%(r["R"][1,1],r["R"][0,0]),{k:v for k,v in r.items() if isinstance(v,(int,float))},flush=True)
