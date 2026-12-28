mstmb	python run.py out/r.json do=march steps=6 scene=straight-mid-b org=-.43,-.37,-.31 kinds=B:1.5 m=2
mstmc	python run.py out/r.json do=march steps=6 scene=straight-mid-b org=-.43,-.37,-.31 kinds=C:1.5 m=2
mtumb	python run.py out/r.json do=march steps=6 scene=turned-mid-b org=-.43,-.37,-.31 kinds=B:1.5 m=2
mtumc	python run.py out/r.json do=march steps=6 scene=turned-mid-b org=-.43,-.37,-.31 kinds=C:1.5 m=2
mstdb	python run.py out/r.json do=march steps=6 scene=straight-dense-c org=-.43,-.37,-.31 kinds=B:1.5 m=2
mstdc	python run.py out/r.json do=march steps=6 scene=straight-dense-c org=-.43,-.37,-.31 kinds=C:1.5 m=2
msldb	python run.py out/r.json do=march steps=6 scene=slant-dense-c org=-.43,-.37,-.31 kinds=B:1.5 m=2
msldc	python run.py out/r.json do=march steps=6 scene=slant-dense-c org=-.43,-.37,-.31 kinds=C:1.5 m=2
slz	python itr.py out/r.json scene=straight-mid-b org=-.43,-.37,-.31 kind=B:1.5 m=2 k2=0 solvers=G,Gf
stz	python itr.py out/r.json scene=turned-mid-b org=-.43,-.37,-.31 kind=B:1.5 m=2 k2=0 solvers=G,Gf
szh5	python itr.py out/r.json scene=straight-mid-b org=-.43,-.37,-.31 kind=B:1 m=1 k2=0 h=.5 solvers=Gf
sld	python itr.py out/r.json scene=straight-mid-b org=-.43,-.37,-.31 kind=B:1.5 m=2 k2=10000 solvers=G,Gf
std	python itr.py out/r.json scene=turned-mid-b org=-.43,-.37,-.31 kind=B:1.5 m=2 k2=10000 solvers=G,Gf
sdh5	python itr.py out/r.json scene=straight-mid-b org=-.43,-.37,-.31 kind=B:1 m=1 k2=10000 h=.5 solvers=Gf
