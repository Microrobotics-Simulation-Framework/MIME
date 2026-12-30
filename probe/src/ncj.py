import sys; sys.path.insert(0,'r8ref'); import form3j as f3; from scene3 import Scene3
for n in sys.argv[1:]: F=f3.Form(Scene3('r8ref/scenes3/%s.json'%n),1.); print(n,'upper count',3*F.nr+sum(b.np*(3*b.nf-2*b.gauge) for b in F.b),'room',3*F.nr,'places',[b.np for b in F.b],'levels',[len(b.lat) for b in F.b],'families',[b.nf for b in F.b],flush=True)
