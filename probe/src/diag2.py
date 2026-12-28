import sys
from look import *
o=dict(z.split('=') for z in sys.argv[1].split(',')); sc=build('shape:rotor:1e3',1.,o); W=[b.world() for b in sc.b]; L=ld(sc); ref,own=truths('',sc,W,L); x,w,lab=pts(sc,W); sc.assemble(x,w,lab,L).solve(); j=3
e=np.zeros(len(x)); c=sc.c[:,j]
for q in np.array_split(np.arange(len(x)),max(1,len(x)//6000)):
    gx,gy,xx,xy,yy,_=sc.rows(x[q],lab[q]); e[q]=w[q]*(4*(xy@c)**2+((yy-xx)@c)**2)*np.where(lab[q]==0,1,1e3)
f=ref; U=np.stack([f.z[f.G+d*f.N,j] for d in (0,1)],2); gu=np.einsum('tqia,tib->tqab',f.g,U); D=gu+gu.transpose(0,1,3,2); et=(f.W*(D**2).sum((2,3))/2).sum(1)*np.where(f.lab==0,1,1e3); xt=f.V[f.T].mean(1)
r=np.arange(0,1.5,.1)
for nm,l in (('solid',1),('water',0)):
    print(nm)
    for a,b in zip([0,.2,.3,.35,.38,.4,.42,.45,.5,.6,.8,1.,1.2,1.3,1.6,2],[.2,.3,.35,.38,.4,.42,.45,.5,.6,.8,1.,1.2,1.3,1.6,2,9]):
        R=lambda x:np.hypot(*(x-[4.2,3.05]).T); m=(lab==l)&(R(x)>=a)&(R(x)<b); mt=(f.lab==l)&(R(xt)>=a)&(R(xt)<b); print('  %.2f-%.2f form %.5f truth %.5f'%(a,b,e[m].sum(),et[mt].sum()))
print(e.sum(),et.sum(),sc.P[j,j],ref.P[j,j])
