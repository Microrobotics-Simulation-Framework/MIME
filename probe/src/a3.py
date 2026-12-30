"""2d: ends of gaps, square geometry. truth = C1 bicubic (value, slopes, twist at nodes) least-energy solve; then best fit of the form."""
import numpy as np,sys
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from face import *
from a2 import lat_mean
def out(*a): print(*a,flush=True)
def spl(x,h,lo,hi):
    from scipy.interpolate import BSpline
    n=int(np.ceil((hi-lo)/h)); kn=lo+h*np.arange(-3,n+4); N=n+3; o=[]
    for d in range(3):
        B=np.zeros((len(x),N))
        for i in range(N):
            c=np.zeros(N); c[i]=1; s=BSpline(kn,c,3,extrapolate=False); B[:,i]=np.nan_to_num((s.derivative(d) if d else s)(x))
        o.append(B)
    return o
def strain_prod(J,x,h,bb):
    X,Y=spl(x[:,0],h,bb[0],bb[1]),spl(x[:,1],h,bb[2],bb[3]); a,b=np.meshgrid(np.arange(X[0].shape[1]),np.arange(Y[0].shape[1])); a,b=a.ravel(),b.ravel()
    v,vx,vy,xx,xy,yy=X[0][:,a]*Y[0][:,b],X[1][:,a]*Y[0][:,b],X[0][:,a]*Y[1][:,b],X[2][:,a]*Y[0][:,b],X[1][:,a]*Y[1][:,b],X[0][:,a]*Y[2][:,b]
    J=[q[:,None] for q in J]; F=np.vstack([(J[3]-J[5])*v+2*J[1]*vx-2*J[2]*vy+J[0]*(xx-yy),2*(J[4]*v+J[1]*vy+J[2]*vx+J[0]*xy)]); return F[:,abs(F).max(0)>0]
def axis(lo,hi,cs,big,small=2e-3):
    e={lo,hi}
    for c in cs:
        for sg in (-1,1):
            d=small
            while d<big: 
                if lo<c+sg*d<hi and all(abs(c+sg*d-k)>=.999*d for k in cs): e.add(round(c+sg*d,12))
                d*=2
        e.add(c)
    e=sorted(e); o=[e[0]]
    for q in e[1:]:
        if q-o[-1]<1e-8: continue
        n=int(np.ceil((q-o[-1])/big-1e-9)); s=o[-1]; o+=[s+(q-s)*k/n for k in range(1,n+1)]
    return np.array(o)
def herm(t,h):
    return [np.array([1-3*t*t+2*t**3,h*(t-2*t*t+t**3),3*t*t-2*t**3,h*(t**3-t*t)]),np.array([-6*t+6*t*t,h*(1-4*t+3*t*t),6*t-6*t*t,h*(3*t*t-2*t)])/h,np.array([-6+12*t,h*(-4+6*t),6-12*t,h*(6*t-2)])/h**2]
class Truth:
    def __init__(s,X,Y,solid):
        s.X,s.Y=X,Y; nx,ny=len(X),len(Y); z,w=G(4); z=(z+1)/2;w=w/2; I=[];Jc=[];V=[];P=[];Wt=[]; q=0; s.inside=np.zeros((nx,ny),bool)
        fl=[]
        for i in range(nx-1):
            for j in range(ny-1):
                if solid((X[i]+X[i+1])/2,(Y[j]+Y[j+1])/2): continue
                fl.append((i,j))
        hx=np.array([X[i+1]-X[i] for i,j in fl]);hy=np.array([Y[j+1]-Y[j] for i,j in fl]); s.fl=fl
        for a in range(4):
            for b in range(4):
                Ax=np.array([herm(z[a],h) for h in hx]);Ay=np.array([herm(z[b],h) for h in hy])   # [el,deriv,4]
                q=np.arange(len(fl)); base=(a*4+b)*len(fl)
                P.append(np.c_[X[[i for i,j in fl]]+z[a]*hx,Y[[j for i,j in fl]]+z[b]*hy]); Wt.append(w[a]*w[b]*hx*hy)
                for m in range(4):
                    for n in range(4):
                        ii=np.array([i for i,j in fl])+(m//2);jj=np.array([j for i,j in fl])+(n//2); dof=4*(ii*ny+jj)+(m%2)*1+(n%2)*2
                        I+= [base+q]*2;I[-1]=I[-1]+16*len(fl);Jc+=[dof]*2; V+=[Ax[:,2,m]*Ay[:,0,n]-Ax[:,0,m]*Ay[:,2,n],2*Ax[:,1,m]*Ay[:,1,n]]
        s.P=np.vstack(P);s.w=np.concatenate(Wt);s.B=sp.csr_matrix((np.concatenate(V),(np.concatenate(I),np.concatenate(Jc))),shape=(32*len(fl),4*nx*ny)); s.used=np.asarray(abs(s.B).sum(0)).ravel()>0
    def solve(s,bc):   # bc(x,y)-> None or (v,vx,vy,vxy)
        nx,ny=len(s.X),len(s.Y); u=np.zeros(4*nx*ny); fix=~s.used
        for i in range(nx):
            for j in range(ny):
                r=bc(s.X[i],s.Y[j])
                if r is not None: k=4*(i*ny+j); u[k:k+4]=r; fix[k:k+4]=True
        K=s.B.T@sp.diags(np.tile(s.w,2))@s.B; fr=np.where(~fix)[0]; b=-(K@u)[fr]; Kf=K[fr][:,fr].tocsc(); d=1/np.sqrt(Kf.diagonal()); D=sp.diags(d); u[fr]=d*spsolve(D@Kf@D,d*b); return s.B@u
e=1e-9
cub=lambda t:(3*t*t-2*t**3,6*t-6*t*t)
def scene(name,big):
    L=200.
    if name=='corner':
        X,Y=axis(-6,6,[0.],big),axis(0,6,[0.,1.],big); solid=lambda x,y:x<0 and y>1; surf=[[Side((-L,0),(L,0),0)],[Side((0,L),(0,1),1),Side((0,1),(-L,1),1)]]
        def bc(k):
            def f(x,y):
                if y<e: return (0,0,0,0)
                if x<e and y>1-e: return (1,0,0,0) if k==0 else (y-.5,0,1,0)
                if x<-6+e: c=cub(y); return (c[0],0,c[1],0) if k==0 else (y*y/2,0,y,0)
            return f
        R=[[(0,0),(1,0)],[(0,0),(-.5,1)]]; dens=[12.,1.]; dist=lambda x,y:np.minimum(y,np.where((x<0),1-y,np.where(y>1,x,np.hypot(x,1-y))))
        lab=['flux','slide']; bb=(-6,6,0,6)
    if name=='T':
        X,Y=axis(-6,6,[-.5,.5],big),axis(0,6,[0.,1.],big); solid=lambda x,y:abs(x)>.5 and y>1
        surf=[[Side((-L,0),(L,0),0)],[Side((-.5,L),(-.5,1),1),Side((-.5,1),(-L,1),1)],[Side((L,1),(.5,1),2),Side((.5,1),(.5,L),2)]]
        def bc(k):
            a,b=[(1,0),(1,1)][k]
            def f(x,y):
                if y<e: return (0,0,0,0)
                if y>1-e and x<-.5+e: return (a,0,0,0)
                if y>1-e and x>.5-e: return (b,0,0,0)
                if x<-6+e: c=cub(y); return (a*c[0],0,a*c[1],0)
                if x>6-e: c=cub(y); return (b*c[0],0,b*c[1],0)
                if y>6-e: c=cub(x+.5); return (a+(b-a)*c[0],(b-a)*c[1],0,0)
            return f
        R=[[(0,0),(1,0),(0,0)],[(0,0),(1,0),(1,0)]]; dens=[12.,12.]; lab=['flux round the corner','flux straight on']; bb=(-6,6,0,6)
        cd=lambda x,y,cx:np.where(y>1,np.maximum(cx-abs(x),1e-9),np.where(abs(x)>cx,1-y,np.hypot(cx-abs(x),1-y))); dist=lambda x,y:np.minimum(y,cd(x,y,.5))
    if name=='mouth':
        X,Y=axis(-6,6,[-.5,.5],big),axis(-6,6,[0.],big); solid=lambda x,y:abs(x)>.5 and y<0
        surf=[[Side((-L,0),(-.5,0),0),Side((-.5,0),(-.5,-L),0)],[Side((.5,-L),(.5,0),1),Side((.5,0),(L,0),1)]]
        def bc(k):
            def f(x,y):
                if y<e and x<-.5+e: return (0,0,0,0)
                if y<e and x>.5-e: return (1,0,0,0) if k==0 else (x,1,0,0)
                if y<-6+e: c=cub(x+.5); return (c[0],c[1],0,0) if k==0 else (x*(x+.5)*0+ (x+.5)**2/2,x+.5,0,0)
            return f
        R=[[(0,0),(1,0)],[(0,0),(0,0,1)]]; dens=[12.,1.]; lab=['flux','slide']; bb=(-6,6,-6,6); dist=lambda x,y:np.where(y<0,.5-abs(x),np.where(abs(x)>.5,y,np.hypot(.5-abs(x),y)))
    return X,Y,solid,surf,bc,R,dens,lab,bb,dist
def shares(rule,surf,W):
    ng=len(surf); al=[s for S in surf for s in S]
    if rule=='mean':
        def f(x):
            d=[lat_mean(x,S) for S in surf]; o=[];P=0
            for b in range(ng):
                q=(1-np.minimum(d[b]/W,1)**4)
                for c in range(ng):
                    if c!=b: q=q*(1-(d[b]/(d[b]+d[c]))**4)
                s=np.maximum(1-q,1e-300)**.25; o.append(H(s)); P=P+d[b]*s*(1-s)**2
            return np.array(o+[P])
    else:
        op=Opt(p={'p1':1,'p2':2,'opp':'opp'}[rule],W=W)
        def f(x): sh,P,_=measure(x,al,ng,op); return np.vstack([sh,P.sum(0)[None]])
    return lambda x:np.hstack([f(c) for c in np.array_split(x,max(1,len(x)//3000))])
if __name__=='__main__':
    name,big=sys.argv[1],float(sys.argv[2]); X,Y,solid,surf,bc,R,dens,lab,bb,dist=scene(name,big); T=Truth(X,Y,solid); out(name,'cells',len(T.fl),'points',len(T.P)); n=len(T.P); tr=[T.solve(bc(k)) for k in range(2)]; w2=np.tile(T.w,2); sw=np.sqrt(w2)
    out('truth energies',[(t**2*w2).sum() for t in tr]); D=dist(*T.P.T); assert D.min()>0,D.min(); ng=len(surf); x,y=T.P.T
    for rule in sys.argv[4].split(','):
        j=jets(shares(rule,surf,float(sys.argv[3])),T.P,np.minimum(D/2,2e-3)); tot=j[:,:ng].sum(1); out(rule,'share sum min %.3f max %.3f'%(tot[0].min(),tot[0].max())); room=-tot; room[0]+=1
        for cell in (4.,2.,1.):
            A=np.hstack([strain_prod(room,T.P,cell,bb)]+([] if 'nobub' in sys.argv else [strain_prod(j[:,ng],T.P,cell/2,bb)]))*sw[:,None]; sc=np.linalg.norm(A,axis=0); A/=sc
            F0=[]
            for k in range(2):
                f=0
                for g in range(ng):
                    r=tuple(R[k][g])+(0,)*(3-len(R[k][g])); f=f+np.concatenate([(j[3,g]-j[5,g])*(r[0]+r[1]*y+r[2]*x)+2*j[1,g]*r[2]-2*j[2,g]*r[1],2*(j[4,g]*(r[0]+r[1]*y+r[2]*x)+j[1,g]*r[1]+j[2,g]*r[2])])
                F0.append(f)
            b=np.array([(tr[k]-F0[k])*sw for k in range(2)]).T; N=A.T@A; ew,V=np.linalg.eigh(N); ok=ew>1e-11*ew[-1]; c=V[:,ok]@((V[:,ok].T@(A.T@b))/ew[ok][:,None]); rr=(b-A@c)**2; res=rr.sum(0); tips={'corner':[(0,1)],'T':[(-.5,1),(.5,1)],'mouth':[(-.5,0),(.5,0)]}[name]; rt=np.tile(np.min([np.hypot(x-a,y-c2) for a,c2 in tips],0),2)
            loc=' '.join('/'.join('%.0f'%(100*rr[rt<q,k].sum()/res[k]) for q in (.05,.2,.5,1.)) for k in range(2))
            out(f'{name} {rule:5s} room cell {cell:g} ({A.shape[1]} numbers): excess in gap widths:',' '.join(f'{l} {r/d:.4f} ({100*r/(t**2*w2).sum():.3g} % of all)' for l,r,d,t in zip(lab,res,dens,tr)),'| % of the miss within .05/.2/.5/1 gap of a tip:',loc)
