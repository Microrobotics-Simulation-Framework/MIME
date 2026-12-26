"""rigid disc of radius 1 in an 8 x 8 room through the lattice form: resistance to approach and sliding"""
import sys,numpy as np,sx,time; from cases import *
def R(g,n,o,ng=12,soft=None):
    cv=[sx.Ell(4.3/8,(1+g)/8,1/8),sx.Box()]; sc=sx.Scene(cv,"rf",[1.,1.],[None,None]); xl=sx.grade(4.3/8,.35*np.sqrt(g)/8,.4); z=lambda x,y,k:(0*x,)*3
    M=[]
    for k in range(3): r=sx.run(sc,n,o,z,ng,xl=xl,yl=[(1+g)/8],FT=np.eye(3)[k]); M.append(r["U"])
    return np.linalg.inv(np.array(M)),r
if __name__=="__main__":
    for g in map(float,sys.argv[1].split(",")):
        for n in map(int,sys.argv[2].split(",")):
            for ng in (12,16): t=time.time(); M,r=R(g,n,"12",ng); print("LRIG",g,"cell",8/n,ng,"approach %.8e along %.8e"%(M[1,1],M[0,0]),"asym %.0e"%abs(M-M.T).max(),"N",r["N"],"nnz",r["nnz"],"res %.0e"%r["res"],"%.0fs"%(time.time()-t),flush=True)
