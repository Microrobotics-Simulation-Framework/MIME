"""Own fitted mesh: degree 2 on triangles cut in three (row count fixed at every shape), broken linear pressure.
hist s : relay started at 6 phases, energy at one pose.  hair s : jump of the energy when the birth pose moves by a hair."""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.spatial import Delaunay
X,Y=9.,6.
L6=np.array([[.816847572980459,.091576213509771,.091576213509771],[.108103018168070,.445948490915965,.445948490915965]])
QL=np.vstack([np.roll(l,k) for l in L6 for k in range(3)]); QW=np.repeat([.109951743655322,.223381589678011],3)
def solve(p,T,vb,a,lin=None):
    """p nodes, T macro triangles, vb(points)->(mask,values) of prescribed velocity; returns 2*J, v"""
    nm=len(p); c=p[T].mean(1); p=np.vstack([p,c]); k=nm+np.arange(len(T))
    t=np.vstack([np.c_[T[:,[0,1]],k],np.c_[T[:,[1,2]],k],np.c_[T[:,[2,0]],k]])
    e=np.sort(np.vstack([t[:,[1,2]],t[:,[2,0]],t[:,[0,1]]]),1); u,inv=np.unique(e,axis=0,return_inverse=True); inv=inv.ravel()
    m=len(t); D=np.c_[t,len(p)+inv.reshape(3,m).T]; P=np.vstack([p,p[u].mean(1)]); n=len(P)
    A=p[t]; d1=A[:,1]-A[:,0]; d2=A[:,2]-A[:,0]; det=d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0]; ar=abs(det)/2
    g=np.empty((m,3,2)); g[:,1]=np.c_[d2[:,1],-d2[:,0]]/det[:,None]; g[:,2]=np.c_[-d1[:,1],d1[:,0]]/det[:,None]; g[:,0]=-g[:,1]-g[:,2]
    I=[(1,2),(2,0),(0,1)]
    N=np.c_[QL*(2*QL-1),np.array([4*QL[:,i]*QL[:,j] for i,j in I]).T]
    G=np.empty((m,6,6,2))
    for q,l in enumerate(QL):
        for i in range(3): G[:,q,i]=(4*l[i]-1)*g[:,i]
        for r,(i,j) in enumerate(I): G[:,q,3+r]=4*(l[i]*g[:,j]+l[j]*g[:,i])
    w=QW[None]*ar[:,None]
    H=np.einsum('mq,mqai,mqbj->mabij',w,G,G); M=np.einsum('mq,qa,qb->mab',w,N,N)
    KE=np.zeros((m,12,12)); lap=H[...,0,0]+H[...,1,1]
    for i in range(2):
        for j in range(2): KE[:,6*i:6*i+6,6*j:6*j+6]=H[...,j,i]+(lap+a*M if i==j else 0)
    BE=np.einsum('mq,qr,mqai->mria',w,QL,G).reshape(m,3,12)/np.sqrt(ar)[:,None,None]
    dof=np.c_[D,D+n]; r=np.arange(m)[:,None]*3+np.arange(3)
    K=sp.csr_matrix((KE.ravel(),(np.repeat(dof,12,1).ravel(),np.tile(dof,(1,12)).ravel())),(2*n,2*n))
    B=sp.csr_matrix((BE.ravel(),(np.repeat(r,12,1).ravel(),np.tile(dof,(1,3)).ravel())),(3*m,2*n))
    mk,val=vb(P); mk=np.r_[mk,mk]; v=np.r_[val[:,0],val[:,1]]; f=np.flatnonzero(~mk); b=np.flatnonzero(mk)
    Bf=B[:,f][1:]; S=sp.bmat([[K[f][:,f],Bf.T],[Bf,-1e-11*sp.eye(3*m-1)]]).tocsc()
    rhs=np.r_[-K[f][:,b]@v[b],-(B[:,b]@v[b])[1:]]; lu=sla.splu(S); x=lu.solve(rhs); x+=lu.solve(rhs-S@x); v[f]=x[:len(f)]
    return v@K@v, abs(B@v).max(), 3*m
class Box:
    def __init__(S,W,H,th): S.W,S.H,S.th=W,H,th; c,s=np.cos(th),np.sin(th); S.R=np.array([[c,-s],[s,c]])
    def loc(S,p,q): return (p-q)@S.R
    def sd(S,p,q): d=abs(S.loc(p,q))-[S.W/2,S.H/2]; return np.minimum(d.max(1),0)+np.hypot(*np.maximum(d,0).T)
def mesh(q,s,B,grade=1.):
    r=lambda L:np.linspace(0,L,int(np.ceil(L/s-1e-9))+1)
    x,y=r(X),r(Y); wall=np.vstack([np.c_[x,0*x],np.c_[x,0*x+Y],np.c_[0*y,y][1:-1],np.c_[0*y+X,y][1:-1]])
    h=lambda L:np.linspace(-L/2,L/2,int(np.ceil(L/(s*.6)))+1); a,b=h(B.W),h(B.H)
    bd=np.vstack([np.c_[a,0*a-B.H/2],np.c_[a,0*a+B.H/2],np.c_[0*b-B.W/2,b][1:-1],np.c_[0*b+B.W/2,b][1:-1]])@B.R.T+q
    dy=s*.866; gy=np.arange(dy*.9,Y-.5*dy,dy); P=np.vstack([np.c_[np.arange(s*.8+.5*s*(i%2),X-.5*s,s),0*np.arange(s*.8+.5*s*(i%2),X-.5*s,s)+t] for i,t in enumerate(gy)])
    P=P[B.sd(P,q)>.55*s]; p=np.vstack([wall,bd,P]); T=Delaunay(p).simplices
    T=T[B.sd(p[T].mean(1),q)>1e-9]; ar=area(p,T); T=T[abs(ar)>1e-9]; sw=area(p,T)<0; T[sw]=T[sw][:,[0,2,1]]
    tot=area(p,T).sum(); assert abs(tot-(X*Y-B.W*B.H))<1e-8,tot
    return p,T,len(wall),len(bd)
def area(p,T): a,b,c=p[T[:,0]],p[T[:,1]],p[T[:,2]]; return ((b-a)[:,0]*(c-a)[:,1]-(b-a)[:,1]*(c-a)[:,0])/2
def stretch(M,dq):
    p,T,nw,nb=M; e=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); w=np.tile(1/area(p,T),3); n=len(p)
    A=sp.coo_matrix((w,(e[:,0],e[:,1])),(n,n)); A=(A+A.T).tocsr(); L=sp.diags(np.asarray(A.sum(1)).ravel())-A
    d=np.zeros((n,2)); d[nw:nw+nb]=dq; f=np.r_[nw+nb:n]; d[f]=sla.spsolve(L[f][:,f].tocsc(),-L[f][:,nw:nw+nb]@d[nw:nw+nb]); p2=p+d
    return p2,T,nw,nb
def qual(p,T):
    l=sum(((p[T[:,i]]-p[T[:,(i+1)%3]])**2).sum(1) for i in range(3)); return (4*3**.5*area(p,T)/l).min()
def energy(M,q,B,a,U):
    def vb(P):
        lo=B.sd(P,q)<1e-9; rm=(P[:,0]<1e-9)|(P[:,0]>X-1e-9)|(P[:,1]<1e-9)|(P[:,1]>Y-1e-9)
        d=P-q; v=np.c_[U[0]-U[2]*d[:,1],U[1]+U[2]*d[:,0]]; v[~lo]=0; return lo|rm,v
    return solve(M[0],M[1],vb,a)
if __name__=='__main__':
    B=Box(2.4,1.6,.3); e=np.array([1,.6])/np.hypot(1,.6); q0=np.array([3.4,2.7]); mode,s=sys.argv[1],float(sys.argv[2]); Us=[(1,0,0),(0,1,0),(0,0,1)]
    if mode=='hist':
        L=.25; z=.37   # marks every L, each mesh used within L of its mark (life 0.5)
        R=[]
        for ph in np.arange(6)/6:
            x=(z/L-ph); m=np.floor(x); x-=m; t=x*x*(3-2*x); E=0; row=[]
            for k,wt in((m,1-t),(m+1,t)):
                b=(k+ph)*L; M=stretch(mesh(q0+b*e,s,B),(z-b)*e); g=qual(*M[:2]); assert g>0
                En=np.array([[energy(M,q0+z*e,B,a,U)[0] for U in Us] for a in(0,1e4)]); E=E+wt*En; row.append(En)
            R.append(E); print('hist',s,'phase %.2f t %.2f qual %.2f'%(ph,t,g),'rest',np.round(E[0],4),'dense',np.round(E[1],3),'pair differs %.2f %%'%(100*abs(row[0]/row[1]-1).max()),flush=True)
        R=np.array(R); print('SPREAD %%, side %g rest / dense'%s,np.round(100*np.ptp(R,axis=0)/R.mean(0),3).tolist(),'mean',np.round(R.mean(0),4).tolist())
    if mode=='hair':
        sig=lambda b:(lambda M:(len(M[0]),hash(np.unique(np.sort(M[1],1),axis=0).tobytes())))(mesh(q0+b*e,s,B))
        bs=np.linspace(0,.25,251)+1e-7; S=[sig(b) for b in bs]; ch=[i for i in range(250) if S[i]!=S[i+1]]; print('hair',s,'different meshes met on .25 of travel (spacing .001):',len(ch),flush=True); J=[]
        for i in ch[::max(1,len(ch)//8)][:8]:
            l,r,sl=bs[i],bs[i+1],S[i]
            for _ in range(24):
                c=(l+r)/2
                if sig(c)==sl: l=c
                else: r=c
            z=(l+r)/2+.12; v=[[energy(stretch(mesh(q0+b*e,s,B),(z-b)*e),q0+z*e,B,a,U)[0] for a in(0,1e4) for U in Us] for b in(l,r,l-1e-10)]
            v=np.array(v); J.append(abs(v[1]/v[0]-1)); print('hair',s,'birth %.6f gap in birth %.0e jump %%'%(l,r-l),np.round(100*J[-1],4),'control %.0e'%(100*abs(v[2]/v[0]-1).max()),flush=True)
