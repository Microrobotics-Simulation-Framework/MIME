"""python go.py case args.. : one scene, its fitted reference, the lattice form at several lattices"""
import sys,time,json; from cases import *
c=1/32; LD=dict(fB=fB,pin0=pin(0),pin1=pin(1),pin2=pin(2),push0=push(0),push1=push(1))
def go(tag,sc,ld,T,opts,ns,ng=10,**k):
    vis=float(sum(T["vis"])); print("TRUTH",tag,repr(T["P"]),"terr %.0e"%T["terr"],"visc/P %.2f"%(vis/T["P"]),flush=True); out=[]
    for o in opts.split(","):
        for n in ns:
            t0=time.time(); r=sx.run(sc,n,o,ld,ng,**k); print("L",tag,o,n,"err %.3e visc %.3e"%(1-r["P"]/T["P"],(T["P"]-r["P"])/vis),"N %d raw %d nnz %d res %.0e ridge %.0e"%(r["N"],r["raw"],r["nnz"],r["res"],r["ridge"]),"%.0fs"%(time.time()-t0),flush=True); out.append(1-r["P"]/T["P"])
    return out
def plates(b,g,mi,K,where,lds,opts,ns,ng=10):
    """thin ellipse: half thickness b cells, ends g room radii from the wall; 'in' = soft sheet in fluid, 'hole' = slot of fluid in a soft filling"""
    a=R0*(1-g); xl=[]; [xl.extend(sx.grade(C0[0]+s*a,(b*c)**2/4/a,.15,2.5)) for s in (-1,1)]
    if where=="in": sc=plate(a,b*c,[mi,1.],[K,None])
    else: sc=plate(a,b*c,[1.,mi],[None,K]); sc.kind="fs"
    for l in lds.split(","): go(f"plate {where} b {b} g {g} mu {mi} K {K} {l}",sc,LD[l],platetruth(sc,LD[l],(6,8)),opts,ns,ng,xl=xl)
def disc(r,g,mi,K,lds,opts,ns,ng=12):
    """round body of radius r, gap g cells above the lowest wall point"""
    g=g*c; sc=nested([r,R0],[R0-r-g],[mi,1.],[K,None],"sf"); w=np.sqrt(g*r)
    for l in lds.split(","): go(f"disc r {r} g {g/c:g} mu {mi} K {K} {l}",sc,LD[l],truth(sc,LD[l],(7,9),8,.03*w/r),opts,ns,ng,xl=sx.grade(C0[0],.5*w,.2))
def film(r,t,g,m0,m1,K1,lds,opts,ns,ng=12):
    """round body r in a round shell (inner radius .28, thickness t cells), film of g cells between them at the lowest point"""
    g=g*c; R1=.28; sc=nested([r,R1,R1+t*c,R0],[R1-r-g],[m0,1.,m1,1.],[None,None,K1,None],"sfsf"); w=np.sqrt(g*r/(1-r/R1))
    LD["sq"]=lambda x,y,k:(0*x,(-1.+0*x if k==0 else r*r/(sc.cv[2].a**2-R1**2)+0*x if k==2 else 0*x),0*x)      # body and shell pressed together, forces in balance
    for l in lds.split(","): go(f"film g {g/c:g} t {t} mu {m0} {m1} K {K1} {l}",sc,LD[l],truth(sc,LD[l],(7,9),8,.03*w/r),opts,ns,ng,xl=sx.grade(C0[0],.5*w,.2))
def ring(t,g,m1,K1,lds,opts,ns,ng=12):
    """soft shell with an off-centre round hole of fluid: least thickness t cells, shell concentric, g cells from the room's wall everywhere"""
    R=R0-g*c; r=.2; e=R-r-t*c; sc=nested([r,R,R0],[e],[1.,m1,1.],[None,K1,None],"fsf"); w=np.sqrt(max(t*c,1e-9)*r)
    for l in lds.split(","): go(f"ring t {t} g {g} mu {m1} K {K1} {l}",sc,LD[l],truth(sc,LD[l],(7,9),8,.03*w/r),opts,ns,ng,xl=sx.grade(C0[0],.5*w,.2))
def shell(t,mu,K,lds,opts,ns,ng=10):
    R=[.25,.25+t*c,R0]; mu=[float(x) for x in mu.split("/")]; K=[None if x=="n" else float(x) for x in K.split("/")]; sc=nested(R,(),mu,K,"fsf",[(0,1)] if K[0] else None)
    for l in lds.split(","): go(f"shell t {t} mu {mu} K {K} {l}",sc,LD[l],truth(sc,LD[l]),opts,ns,ng)
if __name__=="__main__":
    import os; NG=os.environ.get('NG'); a=sys.argv; f=dict(plate=plates,disc=disc,film=film,ring=ring,shell=shell)[a[1]]; cv=lambda x: None if x=="n" else float(x) if x.replace(".","",1).replace("e-","",1).replace("e","",1).isdigit() else x
    f(*[cv(x) for x in a[2:-1]],[int(x) for x in a[-1].split(",")],**({'ng':int(NG)} if NG else {}))
