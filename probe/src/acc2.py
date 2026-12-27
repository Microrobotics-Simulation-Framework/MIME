"""Plane accuracy of lists of shapes: stream function = sum_b H_b (rigid + const) + sum_j S_j x lattice splines. Drag = least energy."""
import sys,json,numpy as np
from ac2 import jm,jc,j1,bs3
def geo(o):
    Lx,Ly=12.,9.; t=o['thick']; gp=o['gap']; lo=np.array([4.+o['off'],gp]); return Lx,Ly,lo,lo+np.array([4.,t] if o['pose']=='flat' else [t,4.])
def quad(o):
    Lx,Ly,lo,hi=geo(o); h=o['h']; P=[]; x,w=np.polynomial.legendre.leggauss(o['q'])
    for L,a,b,of in((Lx,lo[0],hi[0],.137),(Ly,lo[1],hi[1],.29)):
        br={0.,L,a,b}|{(k+of)*h for k in range(-1,int(L/h)+2) if 0<(k+of)*h<L}
        for c in(a,b,0.,L):
            for s in(-1,1):
                for q in(.4,.15,.05,.015): 
                    z=c+s*q
                    if 0<z<L: br.add(z)
        br=sorted(br); br=[br[0]]+[v for u,v in zip(br[:-1],br[1:]) if v-u>1e-9]; X=[];W=[]
        for u,v in zip(br[:-1],br[1:]): X.append((u+v)/2+(v-u)/2*x);W.append(w*(v-u)/2)
        P.append((np.concatenate(X),np.concatenate(W)))
    X=np.stack(np.meshgrid(P[0][0],P[1][0],indexing='ij'),-1).reshape(-1,2);W=np.outer(P[0][1],P[1][1]).ravel(); k=~((X>lo)&(X<hi)).all(1); return X[k],W[k]
def shp(o,X):
    H,R,W=shp0(o,X)
    if 'n' in o['shapes']:   # common profile times the slope of the joint wall distance (R5ZFUN2's BQ): third derivatives by differences
        e=1e-4*np.minimum(1,W[:,:1]*0+np.maximum(W[:,:1],1e-3)); D=[]
        for i in(0,1):
            d=np.zeros((1,2));d[0,i]=1; D.append((shp0(o,X+e*d)[2]-shp0(o,X-e*d)[2])/(2*e))
        G=o['_G']
        for i,(a,b) in((0,(4,7)),(1,(7,5))):
            m=np.zeros_like(W); m[:,0]=W[:,1+i];m[:,1]=W[:,a];m[:,2]=W[:,b]; m[:,4]=D[0][:,a];m[:,5]=D[1][:,b];m[:,7]=D[1][:,a]; R.append(jm(G,m))
    return H,R
def shp0(o,X):
    Lx,Ly,lo,hi=geo(o); D=o['D']*o['h']; J=0
    for i,L in((0,Lx),(1,Ly)):
        for s,f in((1,X[:,i]),(-1,L-X[:,i])): J=J+j1(np.stack([f**-2,-2*s*f**-3,6*f**-4],-1),i)
    v=J[:,0]; d0=jc(v**-.5,-.5*v**-1.5,.75*v**-2.5,J)
    q=np.where(X>hi,X-hi,np.where(X<lo,X-lo,0.)); d=np.sqrt((q**2).sum(1)); d1=np.zeros_like(J); d1[:,0]=d; d1[:,1:3]=q/d[:,None]
    for t,(i,j) in((4,(0,0)),(5,(1,1)),(7,(0,1))): d1[:,t]=((i==j)*(q[:,i]!=0)-q[:,i]*q[:,j]/d**2)/d
    if o['dist']=='sm':   # smooth distance: (1/2 integral of 1/r^3 over the closed wall)^(-1/2), in closed form a side
        def smooth(lo,hi):
            T=0
            for ax in(0,1):
                for q in(lo,hi):
                    p=j1(np.stack([X[:,ax]-q[ax],1+0*X[:,0],0*X[:,0]],-1),ax); t=1-ax; a,b=[j1(np.stack([z[t]-X[:,t],-1+0*X[:,0],0*X[:,0]],-1),t) for z in(lo,hi)]
                    pp=jm(p,p); rt=lambda z:(lambda u:jc(u[:,0]**.5,.5*u[:,0]**-.5,-.25*u[:,0]**-1.5,u))(pp+jm(z,z)); inv=lambda u:jc(1/u[:,0],-u[:,0]**-2,2*u[:,0]**-3,u); Ra,Rb=rt(a),rt(b)
                    I1=jm(jm(b,inv(Rb))-jm(a,inv(Ra)),inv(pp)); I2=jm(jm(b,b)-jm(a,a),inv(jm(jm(Ra,Rb),jm(b,Ra)+jm(a,Rb)))); T=T+np.where((a[:,0]*b[:,0]>0)[:,None],I2,I1)
            v=T[:,0]/2; return jc(v**-.5,-.5*v**-1.5,.75*v**-2.5,T/2)
        d0=smooth(np.zeros(2),np.array([Lx,Ly])); d1=smooth(lo,hi)
    ws=[];iv=[]
    for e in(d0,d1):
        v=e[:,0]; on=v<D; ws.append(jc(np.where(on,1/v-2/D+v/D**2,0),np.where(on,-v**-2+1/D**2,0),np.where(on,2*v**-3,0),e)); iv.append(jc(1/v,-v**-2,2*v**-3,e))
    S=sum(ws).copy();S[:,0]+=1/D;v=S[:,0];I=jc(1/v,-v**-2,2*v**-3,S); s=[jm(w,I) for w in ws]
    H=[jc(3*a[:,0]**2-2*a[:,0]**3,6*a[:,0]-6*a[:,0]**2,6-12*a[:,0],a) for a in s]; g=[jc(16*a[:,0]**2*(1-a[:,0])**2,32*a[:,0]*(1-a[:,0])*(1-2*a[:,0]),32*(1-6*a[:,0]+6*a[:,0]**2),a) for a in s]
    chi=-H[0]-H[1];chi[:,0]+=1; R=[]; l=o['shapes']
    V=iv[0]+iv[1];v=V[:,0];W=jc(1/v,-v**-2,2*v**-3,V)
    if '_G' not in o or len(o['_G'])!=len(X) or not o.get('_k'): o['_G']=g[0]+g[1]; o['_k']=1
    for c in l:
        if c=='c':R.append(chi)
        if c=='G':R.append(g[0]+g[1])
        if c=='b':R+=g
        if c=='s':R+=[jm(g[i],s[i]) for i in(0,1)]
        if c=='t':R+=[jm(g[i],jm(s[i],s[i])) for i in(0,1)]
        if c=='k':
            V=iv[0]+iv[1];v=V[:,0];W=jc(1/v,-v**-2,2*v**-3,V); K=jm(W,jm(iv[0],iv[1]))*D; v=K[:,0]; R.append(jm(g[0]+g[1],jc(v**2/(1+v),1-1/(1+v)**2,2/(1+v)**3,K)))
    return H,R,W
def run(o):
    X,W=quad(o); G=0;m=2000
    for i in range(0,len(X),m): A,F=part(o,X[i:i+m],W[i:i+m]); Q=np.concatenate([A,F],1); G=G+Q.T@Q
    n=len(G)-3; d=np.diag(G)[:n]; k=np.where(d>1e-24*d.max())[0]; s=d[k]**-.5; e,U=np.linalg.eigh(G[np.ix_(k,k)]*s[:,None]*s); z=e>1e-13*e[-1]; V=(s[:,None]*U[:,z])*e[z]**-.5
    Y=V.T@G[np.ix_(k,range(n,n+3))]; return np.diag(G)[n:]-(Y**2).sum(0),len(k)
def part(o,X,W):
    o['_k']=0; H,R=shp(o,X); h=o['h'];r=o['r']; Lx,Ly,lo,hi=geo(o); c=(lo+hi)/2
    f=[bs3(r,X[:,i,None]/h-(np.arange(-r,int(L/h)+2)+of))/h**np.arange(3) for i,L,of in((0,Lx,.137),(1,Ly,.29))]
    B=jm(j1(f[0],0)[:,:,None],j1(f[1],1)[:,None,:]).reshape(len(X),-1,10)
    def eps(p): return np.concatenate([2*p[...,7],p[...,5]-p[...,4]])*np.sqrt(np.concatenate([W,W])).reshape((-1,)+(1,)*(p.ndim-2))  # energy = int (2 psi_xy)^2 + (psi_yy-psi_xx)^2 = 2 e:e
    K=0;b=0;E0=0;N=B.shape[1]*len(R)+1
    x0=j1(np.stack([X[:,0]-c[0],1+0*W,0*W],-1),0);y0=j1(np.stack([X[:,1]-c[1],1+0*W,0*W],-1),1)
    lift=[jm(H[1],y0),jm(H[1],-x0),jm(H[1],-.5*(jm(x0,x0)+jm(y0,y0)))]
    A=np.concatenate([eps(jm(S[:,None],B)) for S in R]+[eps(H[1])[:,None]],1); F=np.stack([eps(l) for l in lift],1); return A,F
if __name__=='__main__':
    jobs=[]
    for pose,th in(('flat',4.),('flat',.5),('edge',.5)):
        for gp in(1.5,.1,.01):
            ref=None
            for sh,h,r,q in ([('cbkn',1.,2,7),('cbskn',1.,2,7),('cbkn',.5,2,7)] if len(sys.argv)>2 else [('cbstk',.5,4,8)]+[(s,1.,2,7) for s in('c','cG','cb','cbk','cbsk','cbstk')]+[(s,.5,2,7) for s in('c','cG','cb','cbsk')]+[('cbsk',.5,3,8)]):
                if len(sys.argv)>1 and sys.argv[1]!='%s%g_%g'%(pose,th,gp): continue
                for D in((2.,4.) if h==1. and len(sys.argv)<3 else(2.,)):
                    E,n=run(dict(pose=pose,thick=th,gap=gp,h=h,r=r,q=q,D=D,shapes=sh,off=.4,dist='sm')); ref=E if ref is None else np.minimum(ref,E)
                    print(json.dumps(dict(pose=pose,th=th,gap=gp,h=h,r=r,D=D,shapes=sh,dist='sm',E=E.tolist(),n=n)),flush=True)
