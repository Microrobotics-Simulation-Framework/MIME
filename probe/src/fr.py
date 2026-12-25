"""the frozen present form on the same room, rest and path"""
import sys, json, numpy as np, iface, present
def sc(x,g,U=(0,0),rho=0.): return iface.scene("s","g",iface.wall(iface.rect(0,0,8,6)),[iface.disc((x,1+g),1.)],[dict(v=[U[0],U[1],0.])],rho=rho)
if __name__=="__main__":
    for g in (.1,.01):
        for h in (1.,.5,.25): r=present.rest(sc(4.3,g),h); print("FROZEN",g,h,"approach %.6e along %.6e"%(r["R"][1,1],r["R"][0,0]),r["unknowns"],r["matrix"],r["warn"],flush=True)
