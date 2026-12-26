"""what the answer loses when a hole, a body or a layer of vanishing size is taken off the list"""
import sys; from cases import *
c=1/32; one=lambda k,mu,K:sx.Scene([sx.Ell(*C0,R0)],k,[mu],[K])
def P(sc,n,o,ld): r=sx.run(sc,n,o,ld,10,xl=sum([sx.grade(q.cx,q.a/4,.1,3.) for q in sc.cv[:-1] if q.a<.05],[]),yl=sum([sx.grade(q.cy,q.a/4,.1,3.) for q in sc.cv[:-1] if q.a<.05],[])); return r["P"],r["res"]
def two(R,kd,mu,K): return sx.Scene([sx.Ell(C0[0]+.071,C0[1]-.033,R),sx.Ell(*C0,R0)],kd,mu,K)
if __name__=="__main__":
    n=int(sys.argv[1]); o="kfa12"; w=sys.argv[2]
    if w=="true":
        nm,mu,K="hole of fluid in gas, plain distance",[1.,.1],[None,1.]
        for s in (4,1,.3,.1,.01): sc=two(s*c,"fs",mu,K); T=truth(sc,fB); sc.cv[0].true=True; p,q=P(sc,n,o,fB); print("BIRTH",nm,n,"radius",s,"err %.3e terr %.0e"%(1-p/T["P"],T["terr"]),"res %.0e"%q,flush=True)
    elif w=="hole":
        for nm,kd,mu,K in (("hole of fluid in gas","fs",[1.,.1],[None,1.]),("stiff grain in gas","ss",[1e3,.1],[None,1.]),("hole of fluid in thick fluid","fs",[1.,10.],[None,None]),("soft gas body in fluid","sf",[.1,1.],[1.,None]),("stiff body in fluid","sf",[1e3,1.],[None,None])):
            p0,_=P(one(kd[1],mu[1],K[1]),n,o,fB); T0=truth(one(kd[1],mu[1],K[1]),fB)["P"]; print("NONE",nm,n,"err %.3e"%(1-p0/T0),flush=True)
            for s in (4,1,.3,.1,.01,1e-3): R=s*c; sc=two(R,kd,mu,K); p,q=P(sc,n,o,fB); T=truth(sc,fB); print("BIRTH",nm,n,"radius",s,"form %.3e truth %.3e"%(p/p0-1,T["P"]/T0-1),"err %.3e terr %.0e"%(1-p/T["P"],T["terr"]),"res %.0e"%q,flush=True)
    else:
        S0=one("f",1.,None); p0,_=P(S0,n,o,fB); T0=truth(S0,fB)["P"]; print("PLAIN",n,"err %.3e"%(1-p0/T0))
        for nm,mu,K in (("shell thin fluid",.02,None),("shell gas",1.,1.)):
            for t in (1,.1,.01,1e-3,1e-4): sc=nested([.25,.25+t*c,R0],(),[1.,mu,1.],[None,K,None],"fsf"); p,q=P(sc,n,o,fB); T=truth(sc,fB)["P"]; print("BIRTH",nm,n,"thickness",t,"form %.3e"%(p/p0-1),"truth %.3e"%(T/T0-1),"err %.3e"%(1-p/T),"res %.0e"%q,flush=True)
