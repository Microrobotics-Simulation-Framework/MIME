from att import *
r=build('edge:8.55e-06:1e+06:6.92e+03:0.0425',{}); A,B=r.films[0]; xc=4-.0425; h=math.sqrt(.7*8.55e-6)
x=A[:,0]-xc; print(len(x),h), 'max step/h near', max(np.diff(x)[abs(x[1:])<4*h]/h, default=0)); 0 and print(np.c_[x/h,np.r_[np.diff(x)/h,0],(B-A)[:,1]/8.55e-6][abs(x)<8*h].round(2)); 
P=r.W[1]; k=np.argsort(P[:,0]); print('dups',np.hypot(*(P-np.roll(P,-1,0)).T).min())
