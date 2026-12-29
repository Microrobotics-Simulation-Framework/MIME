from mine import *; import mine, time, sys
def pad(g,q,k,mu,nl=2):
    P=np.array([[3.4,g],[5.,g],[5.,1.2+g],[3.4,1.2+g]]); x=grade(3.4,5.,[(3.4,.3*q*g),(5.,.3*q*g)],.15*q); F=[(np.c_[x,0*x],np.c_[x,0*x+g])]; M=mesh([P],F,[(a,b,.3*g) for a in (3.4,5.) for b in (0,g)]+[(a,1.2+g,.01) for a in (3.4,5.)],(8.,6.),q,nl)
    A=1.92;c=(4.2,.6+g);J=A*(1.6**2+1.2**2)/12
    return Ref(M,[mu],[(0,lambda x:np.c_[0*x[:,0],0*x[:,0]+1/A]),(0,lambda x:np.c_[0*x[:,0]+1/A,0*x[:,0]]+(.6+g)/J*np.c_[-(x[:,1]-c[1]),x[:,0]-c[0]])],k)
for g,mu in ((1e-2,1e6),(1e-3,1e2),(1e-6,1e2),(1e-6,1e6)):
    for mine.DEL in (1e-5,1e-7,1e-9):
        t=time.time(); r=pad(g,1.4,3,mu); print(g,mu,mine.DEL,r.nt,'P',np.diag(r.P),'x formula',r.P[0,0]/(g/1.6)**3,r.P[1,1]/(g/1.6),'bad %.0e div %.0e it %d last %.0e'%(r.bad,r.dv.max(),r.it,r.last),'%.0fs'%(time.time()-t),flush=True)
