"""Exact straight-line integrals of matched lattice splines from anchor y to x, with first and second x-derivatives."""
import numpy as np, numba as nb
@nb.njit(cache=True)
def bas(p,x,o):  # o[j] = B(x-(c-p+j)) , c=floor(x): values of the p+1 splines of degree p alive at x, with 1st, 2nd derivative
    c=int(np.floor(x)); t=x-c
    if p==1: o[0]=(1-t,-1.,0.);o[1]=(t,1.,0.)
    elif p==2: o[0]=((1-t)**2/2,t-1,1.);o[1]=(.5+t-t*t,1-2*t,-2.);o[2]=(t*t/2,t,1.)
    else:
        u=1-t; o[0]=(u**3/6,-u*u/2,u);o[1]=((3*t**3-6*t*t+4)/6,(3*t*t-4*t)/2,3*t-2);o[2]=((3*u**3-6*u*u+4)/6,-(3*u*u-4*u)/2,3*u-2);o[3]=(t**3/6,t*t/2,t)
    return c
@nb.njit(cache=True)
def psi(r,X,Y,J,lo,nw,gx,gw):
    # returns P (Nq, 3*nf, 10): sum_k rho_k(x) * I_k jets ; J (Nq,K,10) in order value,1,2,3,11,22,33,12,13,23
    Nq,K=J.shape[0],J.shape[1]; nf=nw[0]*nw[1]*nw[2]; P=np.zeros((Nq,3*nf,10)); F=np.zeros((3*nf,10)); used=np.zeros(3*nf,np.bool_); L=np.empty(3*nf,np.int64)
    pa=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)); br=np.empty(64); B=np.zeros((3,4,3));M=np.zeros((3,4,3)); f=np.zeros((3,4,3)); d=np.zeros(10)
    for q in range(Nq):
        for k in range(K):
            on=False
            for t in range(10): on=on or J[q,k,t]!=0
            if not on: continue
            x=X[q];y=Y[k];v=x-y; m=0; br[0]=0.;m=1; nl=0
            for i in range(3):
                a=min(x[i],y[i]);b=max(x[i],y[i])
                for z in range(int(np.floor(a))+1,int(np.ceil(b))):
                    br[m]=(z-y[i])/v[i];m+=1
            br[m]=1.;m+=1; bb=np.sort(br[:m])
            for sgm in range(m-1):
                h=bb[sgm+1]-bb[sgm]
                if h<1e-14: continue
                mid=y+(bb[sgm]+h/2)*v
                for gp in range(len(gx)):
                    s=bb[sgm]+h*(gx[gp]+1)/2; w=h*gw[gp]/2; c0=np.zeros(3,np.int64)
                    for i in range(3):
                        c=np.floor(mid[i]); zz=min(max(y[i]+s*v[i],c),c+1-1e-15*max(1.,abs(c)+1)); c0[i]=bas(r,zz,B[i]); bas(r-1,zz,M[i])
                    for cm in range(3):
                        n0=r+1-(cm==0);n1=r+1-(cm==1);n2=r+1-(cm==2)
                        for i in range(3): f[i]=M[i] if i==cm else B[i]
                        e0=c0[0]-(r-(cm==0))-lo[0];e1=c0[1]-(r-(cm==1))-lo[1];e2=c0[2]-(r-(cm==2))-lo[2]
                        for a0 in range(n0):
                            for a1 in range(n1):
                                for a2 in range(n2):
                                    u=f[0,a0];g=f[1,a1];o=f[2,a2]
                                    id_=cm*nf+((e0+a0)*nw[1]+e1+a1)*nw[2]+e2+a2
                                    d[0]=u[0]*g[0]*o[0];d[1]=u[1]*g[0]*o[0];d[2]=u[0]*g[1]*o[0];d[3]=u[0]*g[0]*o[1]
                                    d[4]=u[2]*g[0]*o[0];d[5]=u[0]*g[2]*o[0];d[6]=u[0]*g[0]*o[2];d[7]=u[1]*g[1]*o[0];d[8]=u[1]*g[0]*o[1];d[9]=u[0]*g[1]*o[1]
                                    if not used[id_]: used[id_]=True;L[nl]=id_;nl+=1
                                    G=F[id_]; vm=v[cm]*w
                                    G[0]+=d[0]*vm
                                    for i in range(3): G[1+i]+=s*d[1+i]*vm
                                    G[1+cm]+=w*d[0]
                                    for t in range(6):
                                        i,j=pa[t]; G[4+t]+=s*s*d[4+t]*vm
                                        if j==cm: G[4+t]+=w*s*d[1+i]
                                        if i==cm: G[4+t]+=w*s*d[1+j]
            if r==2:  # slope jumps of the degree-1 direction at the crossings
                for cm in range(3):
                    a=min(x[cm],y[cm]);b=max(x[cm],y[cm]); sg=1. if v[cm]>0 else -1.
                    for z in range(int(np.floor(a))+1,int(np.ceil(b))):
                        s=(z-y[cm])/v[cm]; o1=(cm+1)%3;o2=(cm+2)%3
                        c1=bas(2,y[o1]+s*v[o1],B[o1]);c2=bas(2,y[o2]+s*v[o2],B[o2]); ix=np.zeros(3,np.int64)
                        for j in range(3):   # M_i, i=z-2,z-1,z : slope jump 1,-2,1
                            jp=-2. if j==1 else 1.
                            ix[cm]=z-2+j-lo[cm]
                            for a1 in range(3):
                                for a2 in range(3):
                                    ix[o1]=c1-2+a1-lo[o1];ix[o2]=c2-2+a2-lo[o2]
                                    id_=cm*nf+(ix[0]*nw[1]+ix[1])*nw[2]+ix[2]
                                    if not used[id_]: used[id_]=True;L[nl]=id_;nl+=1
                                    F[id_,4+cm]+=s*s*jp*sg*B[o1,a1,0]*B[o2,a2,0]
            R=J[q,k]
            for e in range(nl):
                G=F[L[e]];T=P[q,L[e]]
                T[0]+=G[0]*R[0]
                for i in range(3): T[1+i]+=G[0]*R[1+i]+G[1+i]*R[0]
                for t in range(6):
                    i,j=pa[t]; T[4+t]+=G[0]*R[4+t]+G[4+t]*R[0]+G[1+i]*R[1+j]+G[1+j]*R[1+i]
                G[:]=0; used[L[e]]=False
    return P
