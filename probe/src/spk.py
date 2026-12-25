import sys,json
import tri,lev
from tri import *
def finer(k):
    # split each rule triangle k x k
    out=[]
    x=np.concatenate([(base[4]+i)/k for i in range(k)]); w=np.tile(base[5]/k,k); tri.G4x,tri.G4w=x,w; out=[tri.P7,tri.W7]
    for P,W in ((tri.P12,tri.W12),):
        pp=[];ww=[]
        for i in range(k):
            for j in range(k-i):
                v=np.array([[i,j],[i+1,j],[i,j+1]])/k; T=[v]
                if i+j<k-1: T.append(np.array([[i+1,j+1],[i,j+1],[i+1,j]])/k)
                for v in T:
                    L=np.column_stack([1-v.sum(1),v]); pp.append(P@L); ww.append(W/k**2)
        out+=[np.concatenate(pp),np.concatenate(ww)]
    for m in (tri,lev): m.P7,m.W7,m.P12,m.W12=out
base=(tri.P7,tri.W7,tri.P12,tri.W12,tri.G4x,tri.G4w)
def reset_rules():
    for m in (tri,lev): m.P7,m.W7,m.P12,m.W12,m.G4x,m.G4w=base
def mom(V=0.,sh=(.2,.12),nu=4.5e-4,k=1,steps=12,rule='LEV',n=24,D=.2,x0=.5,NS=128):
    reset_rules(); 
    if k>1: finer(k)
    r=lev.Lev(n,nu,[[x0,.5,0.,*sh,D]],10.,2*np.pi/60,(True,True),NS=NS); r.start([[V,0.,1.]],(V,0.)); o=[]
    r.pts=lambda bod,extra=None: tri.points(r.nx,r.ny,r.h,bod if extra is None else np.vstack([bod,extra]),r.NS,*r.par(),tri.P12,tri.W12,tri.G4x,tri.G4w,r.nx*r.ny*25*k*k+400000*k*k,0 if extra is not None else len(bod))
    e=[r.unit(0,r.b),r.unit(1,r.b)]
    for _ in range(steps):
        M=r.build(r.b)[0]; r.done; a=np.array([x@(M@r.u) for x in e]); U,V0=r.UV(r.u)
        X,C=tri.mesh(r.nx,r.ny,r.h,r.m,r.b,r.NS,*r.par(),r.nx*r.ny*r.m**2*2+60000)
        A0=.5*((X[:,1,0]-X[:,0,0])*(X[:,2,1]-X[:,0,1])-(X[:,1,1]-X[:,0,1])*(X[:,2,0]-X[:,0,0]))
        P0=tri.linmap(X,C,r.h,r.b,r.hw,*r.par(),U,V0,r.nx,r.ny,tri.P12,tri.W12); b=r.momP(A0,X,P0,V0,r.b)[:2]
        area=abs(A0.sum()+r.area[0,0]-1)
        r.step(rule); c=b+np.array(r.log[-1][-3:-1]); M=r.keep[2]; ee=np.array([x@(M@r.u) for x in e]); o.append([np.abs(b-a).max(),np.abs(c-b).max(),np.abs(ee-c).max(),np.abs(ee-a).max(),r.log[-1][13],r.log[-1][14],area])
    return dict(zip('field_to_pieces flight_kick reset total lost res area'.split(),np.array(o).max(0).tolist()))
def speck(a=1e-4,c=0.,nu=4.5e-4,rule='LEV',steps=120,n=24,spt=60,free=0,d=None,share=.1):
    reset_rules(); NS=120; h=1/n; ph=np.radians(34.5); nn=np.array([np.cos(ph),np.sin(ph)]); off=np.array([.31,.17])
    if d is None: d=np.sqrt(2*a*nn[0]*nn[1])
    R=((np.array([3,2])-off)@nn-d)/np.cos(np.pi/NS)*h; dt=2*np.pi/spt; V=c*h/dt; x=(n//2+off)*h
    r=lev.Lev(n,nu,[[x[0],x[1],0.,R,R,.2]],10.,dt,(True,True),NS=NS,share=share,hold=None if free else [[V,0.,1.]]); r.start([[V,0.,1.]],(V,0.)); g=[];e=[];mf=[];mx=[];err=''
    for _ in range(steps):
        try: r.step(rule)
        except Exception as ex: err=repr(ex)[:90]; break
        L=dict(zip(tri.COL,r.log[-1])); g.append(L['raw']); mf.append(L['minfrac']); mx.append(getattr(r,'smax',0.))
        w=r.u-V*r.unit(0,r.b); e.append(.5*w@(r.keep[2]@w))
        if not np.isfinite(e[-1]) or e[-1]>1e3*e[0]: err='blow'; break
    g=np.array(g); 
    return dict(maxraw=float(g.max()),at=int(g.argmax()),sumpos=float(g[g>0].sum()),nup=int((g>1e-10).sum()),n5=int((g>1e-5).sum()),E=e[-1],Eq=e[len(e)//4],minfrac=float(min(mf)),minmax=float(max(mf)),smax=float(max(mx)),smed=float(np.median(mx)),spin=float(r.V[0,2]),err=err)
def free(sh=(.2,.12),V=0.,nu=4.5e-4,dx=0.,steps=120,n=24,rule='LEV'):
    reset_rules(); r=lev.Lev(n,nu,[[.5+dx,.5+.6*dx,0.,*sh,.2]],10.,2*np.pi/60,(True,True)); r.start([[V,0.,1.]],(V,0.)); L=[];err='';k=r.nu_n;h2=r.h**2
    for _ in range(steps):
        try: r.step(rule)
        except Exception as ex: err=repr(ex)[:90]; break
        q=dict(zip(tri.COL,r.log[-1])); M=r.keep[2]; w=r.u-V*r.unit(0,r.b); E=.5*w@(M@w); m=M.diagonal()[:2*k]; e=.5*m*w[:2*k]**2; s=(m>0)&(m<1e-3*h2); j=np.argmax(np.where(s,e,-1)); z=np.argmax(np.where(m>0,abs(w[:2*k]),0))
        L.append([float(x) for x in (q['raw'],E,.5*(r.Mb[0]*(r.V[0]-[V,0,0])**2).sum(),q['minfrac'],getattr(r,'smax',0.),m[j]/h2,e[j]/E,m[z]/h2,abs(w[z]),q['Dk']+q['Dr'],r.V[0,2])])
        if not np.isfinite(E) or E>1e3: err='blow'; break
    a=np.array(L); i=a[:,0].argmax(); g=a[:,0]
    return dict(maxraw=float(g.max()),at=int(i),n4=int((g>1e-4).sum()),n6=int((g>1e-6).sum()),sumpos=float(g[g>0].sum()),spin=float(a[-1,10]),err=err,around=[[float('%.5g'%x) for x in y] for y in a[max(0,i-2):i+6]],log=[[float('%.4g'%y[c]) for c in (0,1,3,4,5,6,7,8)] for y in a])
if __name__=='__main__':
    out=open(sys.argv[1],'a')
    for q in sys.argv[2:]:
        k,q=q.split(':'); c=eval('dict(%s)'%q); l=json.dumps(dict(k=k,c=c,**dict(m=mom,s=speck,f=free)[k](**c))); print(l,flush=True); out.write(l+'\n')
