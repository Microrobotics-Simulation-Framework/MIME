"""points of the one-body shape: volume inside, and the integral of smooth functions over the zone within s.w of the body, against plain random points"""
import sys, numpy as np; import form1b3 as F; from scene3 import Scene3
o={k:float(v) for k,v in (a.split('=') for a in sys.argv[2:])}
for n in sys.argv[1].split(','):
    S=Scene3('scenes3/%s.json'%n); f=F.Form(S,1.,**o); b=f.b[0]; x,w,l,own,_=f.points(); i=own==-2; c=S.bodies[0].c; print(n,'points',len(x),[int((own==k).sum()) for k in (-2,-1,0)],'inside volume off %.1e'%(w[i].sum()/S.bodies[0].vol-1),'moment',(w[i]@(x[i]-c)).round(6), [(((z:=(np.array(q)+p)/2)@S.bodies[0].Q.T)*np.prod(q-p)).round(5).tolist() for p,q in F.sides(S.bodies[0])[3]][:0])
    k=own==0; r=np.random.default_rng(0); R=np.abs(b.half).max()*1.75+f.w; X=c+r.uniform(-R,R,(4000000,3)); d=b.dist(X); m=(d<f.w)&(S.where(X)==-1); V=(2*R)**3; g=lambda y:np.stack([1+0*y[:,0],y[:,0]-c[0],(y[:,2]-c[2])**2,np.sin(y).sum(1),np.maximum(0,1-b.dist(y)/f.w)**2],1); a=(g(x[k])*w[k][:,None]).sum(0); q=np.where(m[:,None],g(X),0); print('  zone: rays',a.round(4),' random',(q.mean(0)*V).round(4),'+-',(q.std(0)/2000*V).round(4))
