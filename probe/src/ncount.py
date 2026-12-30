"""unknowns only (no points, no matrix), frozen settings"""
import sys, time, resource; sys.path.insert(0,'r8tst'); import form3 as f3; from scene3 import Scene3
for n in sys.argv[1:]:
    t=time.time(); F=f3.Form(Scene3('r8tst/scenes3/%s.json'%n),1.); print(n,'unknowns',3*F.nr+sum(b.np*(3*b.nf-2*b.gauge) for b in F.b),'room',3*F.nr,'places',[b.np for b in F.b],'levels',[len(b.lat) for b in F.b],round(time.time()-t,1),'s',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,2),'GiB',flush=True)
