"""Films with the row-true element: level box 2.4 x 1.6 over the floor, structured mesh. Error = worst eigenvalue of Rref^-1 R - 1."""
import sys,numpy as np
from fit import solve,Box
X,Y=9.,6.; W,H=2.4,1.6; x0=3.3
def line(brk,s,small=None,rat=1.7,at=()):
    out=[brk[0]]
    for a,b in zip(brk[:-1],brk[1:]):
        L=b-a; pts=set(np.round(np.linspace(0,L,max(1,int(np.ceil(L/s-1e-9)))+1),14))
        if small:
            c=[]; d=small
            while d<min(s,L/2): c.append(d); d*=rat
            keep=[p for p in pts if (p==0 or a not in at or p>(c[-1] if c else 0)*1.3) and (p==round(L,14) or b not in at or L-p>(c[-1] if c else 0)*1.3)]
            pts=set(keep)|({q for q in c} if a in at else set())|({L-q for q in c} if b in at else set())
        out+=[a+p for p in sorted(pts) if p>1e-14*L and p<L*(1-1e-14)]+[b]
    return np.array(out)
def tri(xs,ys,g):
    nx,ny=len(xs),len(ys); P=np.array([(x,y) for x in xs for y in ys]); T=[]
    for i in range(nx-1):
        for j in range(ny-1):
            mx,my=(xs[i]+xs[i+1])/2,(ys[j]+ys[j+1])/2
            if x0<mx<x0+W and g<my<g+H: continue
            a,b,c,d=i*ny+j,(i+1)*ny+j,(i+1)*ny+j+1,i*ny+j+1; T+=[[a,b,c],[a,c,d]] if (mx>x0+W/2) else [[a,b,d],[b,c,d]]
    T=np.array(T); u,inv=np.unique(T,return_inverse=True); return P[u],inv.reshape(T.shape)
def R(xs,ys,g):
    p,T=tri(xs,ys,g); q=np.array([x0+W/2,g+H/2])
    def E(U):
        def vb(P):
            d=P-q; e=1e-12; b=(abs(d[:,0])<=W/2+e)&(abs(d[:,1])<=H/2+e); rm=(P[:,0]<e)|(P[:,0]>X-e)|(P[:,1]<e)|(P[:,1]>Y-e)
            v=np.c_[U[0]-U[2]*d[:,1],U[1]+U[2]*d[:,0]]; v[~b]=0; return b|rm,v
        z=solve(p,T,vb,0.); miss.append(z[1]); return z[0]
    I=np.eye(3); M=np.diag([E(i) for i in I])
    for i in range(3):
        for j in range(i): M[i,j]=M[j,i]=(E(I[i]+I[j])-M[i,i]-M[j,j])/2
    return M,len(T)
if __name__=='__main__':
    for g in [float(a) for a in sys.argv[1:]]:
        miss=[]; bx,by=[0,x0,x0+W,X],[0,g,g+H,Y]; rim=(x0,x0+W); sm=g/12
        ref=lambda k:R(line(bx,.4/k,sm/k,1.7**(1/k),rim),np.r_[np.linspace(0,g,6*k,endpoint=False),line([g,g+H,Y],.4/k,sm/k,1.7**(1/k),(g,g+H))],g)
        A,n=ref(1)
        err=lambda M:(lambda w:(100*min(w),100*max(w)))(np.linalg.eigvals(np.linalg.solve(A,M)).real-1)
        for nm,x,y in [('side .5',line(bx,.5),np.r_[0,line([g,g+H,Y],.5)]),('side .25',line(bx,.25),np.r_[0,line([g,g+H,Y],.25)]),('side .125',line(bx,.125),np.r_[0,line([g,g+H,Y],.125)]),
                ('side .5 + rim cells to g/2',line(bx,.5,g/2,2.5,rim),np.r_[0,line([g,g+H,Y],.5,g/2,2.5,(g,))]),('same, 2 layers',line(bx,.5,g/2,2.5,rim),np.r_[0,g/2,line([g,g+H,Y],.5,g/2,2.5,(g,))]),
                ('ref coarser',line(bx,.5,sm*2,2.2,rim),np.r_[np.linspace(0,g,4,endpoint=False),line([g,g+H,Y],.5,sm*2,2.2,(g,g+H))])]:
            M,m=R(x,y,g); print('gap %g %-28s triangles %6d (ref %d) error low %.2f high %.2f %%   diag ratio %s row miss %.0e'%((g,nm,m,n)+err(M)+(np.round(np.diag(M)/np.diag(A),4),max(miss))),flush=True)
