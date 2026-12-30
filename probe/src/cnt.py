import sys, time; import importlib; from scene3 import Scene3
F=importlib.import_module(sys.argv[1]); o={k:float(v) for k,v in (a.split('=') for a in sys.argv[4:] if '=' in a)}
for n in sys.argv[2].split(','):
    t=time.time(); f=F.Form(Scene3('scenes3/%s.json'%n),float(sys.argv[3]),**o); print(n,sys.argv[3],o,'unknowns',3*f.nr+sum(b.np*(3*b.nf-2*b.gauge) for b in f.b),'halved',getattr(f,'guess',None),'places',[b.np for b in f.b],[[int((l[2]>=0).sum()) for l in b.lat] for b in f.b],'stop',getattr(f,'stop',None),round(time.time()-t,1),flush=True)
    if 'pts' in sys.argv: x,w,l,_,_=f.points(); print('points',len(x))
import resource; print('GiB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,2))
