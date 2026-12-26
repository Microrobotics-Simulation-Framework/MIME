"""Form L2: Psi + own potentials psi_b + value-and-slope lift on differences + swelling sources (uncut, plainly cut, fitted then cut)."""
import sys,time,os,numpy as np
import sp6,sx,tr,cases
from cases import *
from sp6 import Big,Mesh,lattice,grab,rimjet,c,NG,PP,BIG
RE=[float(v) for v in os.environ.get("RE","1,2").split(",")]; DC=float(os.environ.get("DC",2))
def spl3(n,t): return np.stack([-np.ones_like(t),3*np.ones_like(t),-3*np.ones_like(t),np.ones_like(t)])*n**3
def lat3(n,x,y):
    """splines at points: value and all derivatives to third order: order f x y xx xy yy xxx xxy xyy yyy"""
    N1=(n+3)**2; o=np.zeros((10,len(x),N1)); i=np.clip((x*n).astype(int),0,n-1); j=np.clip((y*n).astype(int),0,n-1); a=list(sx.spl(n,x,i))+[spl3(n,x)]; b=list(sx.spl(n,y,j))+[spl3(n,y)]; r=np.arange(len(x))
    for p in range(4):
        for q in range(4):
            for t,(d,e) in enumerate(((0,0),(1,0),(0,1),(2,0),(1,1),(0,2),(3,0),(2,1),(1,2),(0,3))): o[t,r,(i+p)*(n+3)+j+q]=a[d][p]*b[e][q]
    return o
def geom(E,x,y,room):
    """true distance: d, unit normal n (away from the wall), k and k_t of its Hessian k tt"""
    X,Y=x-E.cx,y-E.cy
    if room: r=np.maximum(np.hypot(X,Y),1e-30); return E.a-r,-X/r,-Y/r,-1/r,0*r
    if E.a==E.b: r=np.maximum(np.hypot(X,Y),1e-30); return r-E.a,X/r,Y/r,1/r,0*r
    a,b=E.a,E.b; q=np.arctan2(np.abs(Y)*a,np.abs(X)*b); X_,Y_=np.abs(X),np.abs(Y); lo,hi=0*q,0*q+np.pi/2
    F=lambda q:(a*a-b*b)*np.cos(q)*np.sin(q)-X_*a*np.sin(q)+Y_*b*np.cos(q)               # zero at the foot; positive before it outside
    for _ in range(70): m=(lo+hi)/2; g=F(m)>0; lo=np.where(g,m,lo); hi=np.where(g,hi,m)
    q=(lo+hi)/2; C,S=np.cos(q),np.sin(q); v=np.sqrt(a*a*S*S+b*b*C*C); nx,ny=b*C/v,a*S/v; d=(X_-a*C)*nx+(Y_-b*S)*ny; ka=a*b/v**3; dk=-3*a*b*(a*a-b*b)*S*C/v**5/v; k=ka/(1+ka*d); kt=dk/(1+ka*d)**3
    sX,sY=np.where(X<0,-1.,1.),np.where(Y<0,-1.,1.); return d,nx*sX,ny*sY,k,kt*sX*sY      # t = (-ny, nx)
def slope(g,T):
    """jet (6) of n.grad f from third-order table T"""
    d,nx,ny,k,kt=[v[:,None] for v in g]; tx,ty=-ny,nx; f1=[T[1],T[2]]; f2=[[T[3],T[4]],[T[4],T[5]]]; f3=[[[T[6],T[7]],[T[7],T[8]]],[[T[7],T[8]],[T[8],T[9]]]]; n=[nx,ny]; t=[tx,ty]
    G=[n[0]*f1[0]+n[1]*f1[1]]; ft=t[0]*f1[0]+t[1]*f1[1]; ftd=[t[0]*f2[0][l]+t[1]*f2[1][l] for l in (0,1)]
    for j in (0,1): G.append(k*t[j]*ft+n[0]*f2[0][j]+n[1]*f2[1][j])
    fn=G[0]
    for j,l in ((0,0),(0,1),(1,1)):
        kl=-k*k*n[l]+kt*t[l]; G.append(kl*t[j]*ft+k*(-k*t[l]*fn*t[j]-ft*k*n[j]*t[l])+k*t[j]*ftd[l]+k*t[l]*ftd[j]+n[0]*f3[0][j][l]+n[1]*f3[1][j][l])
    return np.stack(G)
def dj(g): d,nx,ny,k,_=g; return np.stack([d,nx,ny,k*ny*ny,-k*nx*ny,k*nx*nx])
def ops(geos,T,D):
    """Op_e[f] = w_e f - c_e n_e.grad f, for each wall"""
    a=[]
    for g in geos:
        j=dj(g); d=j[0]; on=d<D; q=np.where(on,d,D); a.append(sx.comp(j,1/q-2/D+q/D**2,-1/q**2+1/D**2,np.where(on,2/q**3,0)))
    one=np.zeros_like(a[0]); one[0]=1/D; S=one+sum(a); sq=[sx.mul(v,sx.mul(v,3*S-2*v)) for v in a+[one]]; G=sx.inv(sum(sq)); Si=sx.inv(S); out=[]
    for g,v,q in zip(geos,a,sq):
        w=sx.mul(q,G); s=sx.mul(v,Si); cc=sx.mul(dj(g),w-sx.mul(s,s))
        if os.environ.get("SL")=="between": R_=S-v; cc=sx.mul(cc,sx.mul(R_-one,sx.inv(R_)))              # slope only as far as another wall stands opposite [R5ATP]
        if os.environ.get("SL")=="none": cc=0*cc
        out.append(sx.mul(w[...,None],T[:6])-sx.mul(cc[...,None],slope(g,T)))
    gg=0*one
    for v in a: q=sx.mul(v,Si); p=-q; p[0]=1-q[0]; p=sx.mul(q,p); gg=gg+sx.mul(p,p)
    return out,sx.mul(gg[...,None],T[:6])
def coefbc(s,src,ybd):
    """uniform-fluid flow with volume source src and given velocity ybd (2nn, nr) on the big rim"""
    import scipy.sparse as sp, scipy.sparse.linalg as sla
    nr=src.shape[-1]; nn,ne,m,mp=s.nn,s.ne,s.m,s.mp; b=np.zeros((2*nn+ne*mp,nr)); I,Jj,X=[],[],[]
    for e in range(ne):
        Nx,Ny,w=s.Nx[e],s.Ny[e],s.w[e]; A=Nx.T*w@Nx; B=Ny.T*w@Ny; C=Nx.T*w@Ny; M=np.block([[2*A+B,C.T],[C,2*B+A]]); dv=np.c_[Nx,Ny]; i=np.r_[s.idx[e],s.idx[e]+nn]; j=2*nn+e*mp+np.arange(mp); b[i]+=dv.T@(w[:,None]*src[e])*0
        b[j]-=s.NP.T@(w[:,None]*src[e]); R=-(s.NP.T*w@dv); Mp=s.NP.T*w@s.NP; I+=[np.repeat(i,2*m),np.repeat(j,2*m),np.tile(i,mp),np.repeat(j,mp)]; Jj+=[np.tile(i,2*m),np.tile(i,mp),np.repeat(j,2*m),np.tile(j,mp)]; X+=[M.ravel(),R.ravel(),R.ravel(),(-Mp/1e11).ravel()]
    n=len(b); A_=sp.coo_matrix((np.concatenate(X),(np.concatenate(I),np.concatenate(Jj))),(n,n)).tocsr(); fr=np.ones(n,bool); fr[:nn][s.bd]=0; fr[nn:2*nn][s.bd]=0; q=np.nonzero(fr)[0]; p=np.nonzero(~fr)[0]; b=b[q]-A_[q][:,p]@ybd[p]; A_=A_[q][:,q].tocsc(); lu=sla.splu(A_); x=lu.solve(b)
    for _ in range(2): x+=lu.solve(b-A_@x)
    y=ybd.copy(); g=q<2*nn; y[q[g]]=x[g]; return y
def quint(t):
    """1 at t<=0, 0 at t>=1, C2; value and two derivatives"""
    t=np.clip(t,0,1); return 1-t**3*(10-15*t+6*t*t),-30*t*t*(1-t)**2,-60*t*(1-t)*(1-2*t)
def kern(z,zq,s,zc):
    """psi and derivatives (jet of the stream function) of zero-net sources s at zq"""
    o=np.zeros((6,len(z)))
    for q in range(0,len(z),400):
        r=z[q:q+400,None]-zq[None]; i=1/r; f0=(np.angle(r/(z[q:q+400,None]-zc))@s)/(2*np.pi); f1=(i@s)/(2*np.pi); f2=-((i*i)@s)/(2*np.pi); o[:,q:q+400]=np.stack([f0,f1.imag,f1.real,f2.imag,f2.real,-f2.imag])
    return o
def fitter(n,out=6):
    """least squares fit of a stream function outside the 4 x 4 square of a spline, up to `out` cells further. Unit cells, square = [0,4]^2, splines with index -3.."""
    g=(np.arange(-out*4,(4+out)*4)+.5)/4; X,Y=[v.ravel() for v in np.meshgrid(g,g,indexing="ij")]; m=~((X>0)&(X<4)&(Y>0)&(Y<4)); X,Y=X[m],Y[m]; L=4+2*out; S=lattice(L,(X+out)/L,(Y+out)/L)/np.array([1,L,L,L*L,L*L,L*L])[:,None,None]
    A=np.concatenate([S[3],np.sqrt(2)*S[4],S[5]]); U,s,V=np.linalg.svd(A,full_matrices=False); k=s>1e-8*s[0]; return X,Y,(V[k].T/s[k])@U[:,k].T,L,out
def go(tag,sc,ld,truthfn,ns,forms,cut=1e-12):
    t0=time.time(); w=len(sc.cv)-1; cu,sb,tb=grab(truthfn,sc,ld); rf=lambda b,m:np.concatenate([np.linspace(p,q,int(np.ceil((q-p)/m-1e-9))+1)[:-1] for p,q in zip(b[:-1],b[1:])]+[[b[-1]]])
    if os.environ.get("RS"): sb=[sb[0]]+[rf(np.asarray(b),float(os.environ["RS"])) for b in sb[1:]]; tb=rf(np.asarray(tb),float(os.environ["RT"]))            # finer elements in open water
    M=Mesh(cu,sb,tb,PP,NG); sh=M.x.shape; f=np.zeros(sh+(2,1)); p0=np.zeros(sh+(1,))
    for e in range(M.ne): q=ld(M.x[e],M.y[e],M.lay[e]); f[e,:,0,0],f[e,:,1,0],p0[e,:,0]=q; p0[e]*=sc.K[M.lay[e]] is not None
    z=np.zeros(sh+(1,)); _,P=M.stokes(sc.mu,sc.K,f,p0,z,z); T=float(P[0]); Rw=sc.cv[w].a; cx,cy=sc.cv[w].cx,sc.cv[w].cy; need=set(" ".join(forms).replace("+"," ").split())
    big=lambda t:cx+1j*cy+(cu[-1](t)-cx-1j*cy)*BIG; ring=np.r_[np.linspace(0,.5,9),.65,.8,1.]; B=Big(cu+[big],sb+[ring],tb,PP,NG); B.Zn=np.zeros(B.nn,complex); g=tr.gll(PP); Zs=[]; cc=cu+[big]; br=sb+[ring]
    for k in range(len(cu)):
        for a,b in zip(br[k][:-1],br[k][1:]):
            for u,v in zip(tb[:-1],tb[1:]): q=(a+b)/2+(b-a)/2*g; t=(u+v)/2+(v-u)/2*g; Zs.append((cc[k](t)[None]*(1-q[:,None])+cc[k+1](t)[None]*q[:,None]).ravel())
    B.Zn[B.idx.ravel()]=np.array(Zs).ravel(); ne=M.ne; x,y=M.x.ravel(),M.y.ravel(); kk=np.repeat(M.lay,sh[1]); wt=M.w.ravel(); MM=np.arange(0,int(os.environ.get("MM",160))+1); bx,by,bw=B.x.ravel(),B.y.ravel(),B.w.ravel(); blay=np.repeat(B.lay,sh[1])
    for n in ns:
        h=1/n; S0=lattice(n,x,y)[0]; act=lambda m:np.nonzero(np.abs(S0[m]).max(0)>0)[0]; A={r:act(kk==r) for r in range(w+1)}; Aall=np.unique(np.concatenate(list(A.values()))); gas=[r for r in range(w+1) if sc.K[r] is not None]; D=DC*h; Yv=Ys=Yp=None; loc={}
        def rimlift(Y,net=False): am,bm,_=B.rim(w,Y,len(tb)-1,PP,Rw,cx,cy,MM); tw=np.where(MM>0,2.,1.)[:,None]; return tw*am,tw*(bm-MM[:,None]*am/Rw)
        ex=lambda q:np.concatenate([q.reshape(sh+(q.shape[1],)),np.zeros((B.ne-ne,sh[1],q.shape[1]))]); vid=[]
        if gas and any(v[0]=="v" for v in need):
            q=[];
            for r in gas: q.append(np.where((kk==r)[:,None],S0[:,A[r]],0)); vid+=[(r,i) for i in A[r]]
            q=np.concatenate(q,1); mt=wt@q; q_v=q; Yv=B.coef(ex(q),0*ex(q)); lv=rimlift(Yv); nv=len(vid)
            if any(v in need for v in("vc","vf")) or any(v[:2] in("vc","vf") for v in need):
                X,Yy,Fi,L,out=fitter(n); from numpy.polynomial.legendre import leggauss; gx,gw=leggauss(7); gg=np.concatenate([(gx+1)/2+i for i in range(4)]); ww=np.tile(gw/2,4); si=np.minimum(gg.astype(int),3); tt=gg-si; pc=np.stack([tt**3,-3*tt**3+3*tt**2+3*tt+1,3*tt**3-6*tt**2+4,(1-tt)**3])[si,np.arange(28)]/6; RX,RY=[v.ravel() for v in np.meshgrid(gg,gg,indexing="ij")]; rho=np.outer(pc*ww,pc*ww).ravel()
                rr=np.zeros((B.ne*sh[1],nv)); ybd=np.zeros((2*B.nn,nv))
                for t,(r,i) in enumerate(vid):
                    ix,iy=(i//(n+3)-3)*h,(i%(n+3)-3)*h; z0=ix+1j*iy; m=(kk==r)&(S0[:,i]>0); zq=np.r_[x[m]+1j*y[m],z0+h*(RX+1j*RY)]; s=np.r_[wt[m]*S0[m,i],-mt[t]*rho]; zc=z0+2*h*(1+1j)
                    vals=kern(z0+h*(X+1j*Yy),zq,s,zc); F=Fi@np.concatenate([vals[3],np.sqrt(2)*vals[4],vals[5]])*h*h; loc[t]=(ix,iy,zq,s,zc,F)
                    U,V=(bx-ix)/h,(by-iy)/h; q=(U>0)&(U<4)&(V>0)&(V<4); C=lambda t:np.where(t<1,t**3,np.where(t<2,-3*(t-1)**3+3*(t-1)**2+3*(t-1)+1,np.where(t<3,3*(t-2)**3-6*(t-2)**2+4,(4-t)**3)))/6; rr[q,t]=C(U[q])*C(V[q])*mt[t]/h/h; p=np.nonzero(B.bd)[0]; j=kern(B.Zn[p],zq,s,zc); ybd[p,t],ybd[B.nn+p,t]=j[2],-j[1]
                Yp=B.coef(rr.reshape(B.ne,sh[1],nv),np.zeros((B.ne,sh[1],nv))); lp=rimlift(Yp); Yd=coefbc(B,ex(q_v)-rr.reshape(B.ne,sh[1],nv),ybd); del rr,ybd
        if "s" in need:
            q=np.concatenate([np.where((kk==r)[:,None],S0[:,A[r]],0) for r in range(w)],1); Ys=B.coef(0*ex(q),ex(q)); ls=rimlift(Ys)
        nm=None;H=None;l=0; sd,sm=np.zeros(len(vid)),np.zeros(len(vid))
        for E in np.array_split(np.arange(ne),max(1,ne//10)):
            for r in np.unique(M.lay[E]):
                Q=E[M.lay[E]==r]; z=(Q[:,None]*sh[1]+np.arange(sh[1])).ravel(); X1,Y1,wz=x[z],y[z],wt[z]; T3=lat3(n,X1,Y1); zero=lambda k:np.zeros((6,len(X1),k)); U=[];N=[]
                soft=[b for b in range(w) if sc.kind[b]!="r"]; near=[b for b in soft if abs(b-r)==1 and sc.kind[r]=="f"] if r else []
                if sc.kind[r]=="f" and r>0:
                    walls=[b for b in (r-1,r) if b<=w]; geos=[geom(sc.cv[b],X1,Y1,b==r) for b in walls]; O,Gb=ops(geos,T3,D); U.append(sx.curl(Gb)[:,:,Aall]); N+=['G']*len(Aall); U.append(sx.curl(T3[:6]-sum(O))[:,:,Aall]); N+=["P"]*len(Aall)
                    for b in soft: U.append(sx.curl(O[walls.index(b)])[:,:,A[b]] if b in walls and b<r else zero(len(A[b]))); N+=["B"]*len(A[b])
                elif r==w:                                                        # ambient soft filling touching the room wall: Psi with the wall lift; the enclosed body joins it by its own potential
                    O,Gb=ops([geom(sc.cv[b],X1,Y1,b==w) for b in (r-1,r)],T3,D); U.append(sx.curl(Gb)[:,:,Aall]); N+=['G']*len(Aall); U.append(sx.curl(T3[:6]-sum(O))[:,:,Aall]); N+=["P"]*len(Aall)
                    for b in soft: U.append(sx.curl(O[0])[:,:,A[b]] if b==r-1 else zero(len(A[b]))); N+=["B"]*len(A[b])
                else:
                    U.append(zero(2*len(Aall))); N+=["G"]*len(Aall)+["P"]*len(Aall)
                    for b in soft: U.append(sx.curl(T3[:6])[:,:,A[b]] if b==r else zero(len(A[b]))); N+=["B"]*len(A[b])
                def lifted(Y,cf):
                    q1,q2=rimjet(X1,Y1,cx,cy,Rw,MM); return B.ev(Q,Y)-sx.curl(np.einsum("jpm,mr->jpr",q1,cf[0],optimize=True).real+np.einsum("jpm,mr->jpr",q2,cf[1],optimize=True).real)
                if Yv is not None: V0=lifted(Yv,lv); U.append(V0); N+=["v"]*nv
                if Ys is not None: V=lifted(Ys,ls); U.append(V); N+=["s"]*V.shape[2]
                if loc:
                    Vp=lifted(Yp,lp); raw=B.ev(Q,Yd); cu_={(k,R):np.zeros((6,len(X1),nv)) for k in "cf" for R in RE}; zz=X1+1j*Y1
                    for t in range(nv):
                        ix,iy,zq,s,zc,F=loc[t]; u,v=(X1-ix)/h,(Y1-iy)/h; ax,ay=np.maximum(np.abs(u-2)-2,0),np.maximum(np.abs(v-2)-2,0); Rm=max(RE); m=(ax<Rm)&(ay<Rm); inn=m&(ax==0)&(ay==0); an=np.nonzero(m&~inn)[0]; inn=np.nonzero(inn)[0]
                        if len(inn)+len(an)==0: continue
                        def Fj(p): return np.tensordot(lattice(L,(u[p]+out)/L,(v[p]+out)/L),F,axes=(2,0))*np.array([1,1/L/h,1/L/h,1/(L*h)**2,1/(L*h)**2,1/(L*h)**2])[:,None]
                        if len(inn): fi=sx.curl(Fj(inn)); 
                        if len(an): ks=kern(zz[an],zq,s,zc); rw=raw[:,an,t]; ks=np.stack([ks[0],-rw[1],rw[0],-rw[4],rw[2],rw[3]]); fa=Fj(an)          # velocities from the solved flow, only the stream value from the sum
                        ed=inn[(np.maximum(np.abs(u[inn]-2),np.abs(v[inn]-2))>1.9)&(sc.kind[r]=='f')]; ed=ed[geom(sc.cv[vid[t][0]],X1[ed],Y1[ed],False)[0]>.3*h] if len(ed) else ed
                        if len(ed): kd=sx.curl(kern(zz[ed],zq,s,zc)); sd[t]=max(sd[t],np.abs(kd[:2]-raw[:2,ed,t]).max())
                        if len(inn): sm[t]=max(sm[t],np.abs(raw[:2,inn,t]).max())
                        for R in RE:
                            if len(inn): cu_["c",R][:,inn,t]=raw[:,inn,t]; cu_["f",R][:,inn,t]=raw[:,inn,t]-fi
                            if len(an):
                                sg=[np.sign(u[an]-2),np.sign(v[an]-2)]; e=[quint(ax[an]/R),quint(ay[an]/R)]; e=[[q[0],q[1]*g_/R/h,q[2]/R/R/h/h] for q,g_ in zip(e,sg)]; et=np.stack([e[0][0]*e[1][0],e[0][1]*e[1][0],e[0][0]*e[1][1],e[0][2]*e[1][0],e[0][1]*e[1][1],e[0][0]*e[1][2]])
                                cu_["c",R][:,an,t]=sx.curl(sx.mul(et,ks)); cu_["f",R][:,an,t]=sx.curl(sx.mul(et,ks-fa))
                    for (k,R),V in cu_.items(): U.append(V+Vp); N+=[f"v{k}{R:g}"]*nv
                U=np.concatenate(U,2); nm=np.array(N); dv=U[2]+U[5]; mu=sc.mu[r]; Rr=[np.sqrt(2*mu)*U[2],np.sqrt(2*mu)*U[5],np.sqrt(mu)*(U[3]+U[4])]
                if sc.K[r] is not None: Rr.append(np.sqrt(sc.K[r])*dv)
                H=np.zeros((len(N),len(N))) if H is None else H
                for q in Rr: q=q*np.sqrt(wz)[:,None]; H+=q.T@q
                f_=ld(X1,Y1,r); l=l+(wz*f_[0])@U[0]+(wz*f_[1])@U[1]+((wz*f_[2])@dv if sc.K[r] is not None else 0)
        out_=[]
        for fo in forms:
            Tm=[];
            for k in fo.split("+"):
                j=np.nonzero(nm==k)[0]
                if not len(j): continue
                I=np.zeros((len(nm),len(j))); I[j,np.arange(len(j))]=1
                if k[0]=="v": q=np.linalg.svd((mt/np.linalg.norm(mt))[None])[2][1:].T; I=I@q                                       # the room is sealed: strengths sum to zero
                Tm.append(I)
            Tm=np.concatenate(Tm,1); HH=Tm.T@H@Tm; ll=Tm.T@l; d=np.sqrt(np.maximum(np.diag(HH),0)); q=d>1e-13*d.max(); HH=HH[np.ix_(q,q)]/d[q]/d[q][:,None]; ev,Qm=np.linalg.eigh(HH); a=Qm.T@(ll[q]/d[q]); r_=[]
            for ct in (cut,1e-9): g_=ev>ct*ev[-1]; r_.append(100*(1-float((a[g_]**2/ev[g_]).sum())/T))
            out_.append(f"{fo}: {r_[0]:.7g} [{r_[1]:.3g}] % ({int(g_.sum())}/{len(q)})")
        print(tag,"n",n,"seam %.0e"%((sd/np.maximum(sm,1e-3*sm.max()+1e-300)).max() if len(sd) else 0),"T %.10e"%T,"pts",len(x)," | ".join(out_),"%.0fs"%(time.time()-t0),flush=True)
if __name__=="__main__":
    cases.C0=(C0[0]+float(os.environ.get("DX",0)),C0[1]); C0=cases.C0; a=sys.argv; k=a[1]; forms=a[-2].split(","); ns=[int(v) for v in a[-1].split(",")]; F=dict(fB=fB,pin0=pin(0),pin1=pin(1),push0=push(0))
    if k=="sheet": sc=plate(R0*float(a[4]),float(a[2])/2*c,[.02,1.],[1.,None]); go(" ".join(a[1:5]),sc,F[a[3]],platetruth,ns,forms)
    if k=="hole": go(" ".join(a[1:3]),sx.Scene([sx.Ell(C0[0]+.071,C0[1]-.033,float(a[2])*c),sx.Ell(*C0,R0)],"fs",[1.,.1],[None,1.]),fB,truth,ns,forms)
    if k=="disc": g=float(a[2])*c; r=float(a[5]); vk=None if a[4]=="n" else float(a[4]); sc=nested([r,R0],[R0-r-g],[float(a[3]),1.],[vk,None],"sf"); wd=np.sqrt(g*r); go(" ".join(a[1:6]),sc,F["push0"],lambda s,l:truth(s,l,(8,),8,.03*wd/r),ns,forms)
    import resource; print("GB %.1f"%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6))
