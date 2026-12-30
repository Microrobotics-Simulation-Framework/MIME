import sys; sys.path.insert(0,'r8tst'); import form3 as f3; from scene3 import Scene3
for n in ('ball3','box3','tilt3','box3-100','block-100-0.35-0','press-100-0.03-0','sheet-100-0.1-3.0-0.1-0'):
    for c in (1.,2/3):
        for o in ({}, dict(W=2.),dict(wall=.5)):
            F=f3.Form(Scene3('r8tst/scenes3/%s.json'%n),c,**o); print(n,round(c,2),o,'unknowns',F.n,[(b.np,b.nf,len(b.lat)) for b in F.b])
