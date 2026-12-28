dc15	python run.py out/r.json do=march steps=6 scene=straight-dense-c org=-.28,-.37,-.31 kinds=C:1.5 m=2
dc2	python run.py out/r.json do=march steps=6 scene=straight-dense-c org=-.28,-.37,-.31 kinds=C:2 m=1
dc15b	python run.py out/r.json do=march steps=6 scene=straight-dense-c org=0,0,0 kinds=C:1.5 m=2
db15b	python run.py out/r.json do=march steps=6 scene=straight-dense-c org=0,0,0 kinds=B:1.5 m=2
szh66m2	python itr.py out/r.json scene=straight-mid-b org=-.43,-.37,-.31 kind=B:1 m=2 k2=0 h=.6666666667 solvers=G
szh5m2	python itr.py out/r.json scene=straight-mid-b org=-.43,-.37,-.31 kind=B:1 m=2 k2=0 h=.5 solvers=G
sdh5m2	python itr.py out/r.json scene=straight-mid-b org=-.43,-.37,-.31 kind=B:1 m=2 k2=10000 h=.5 solvers=G
sth5m2	python itr.py out/r.json scene=turned-mid-b org=-.43,-.37,-.31 kind=B:1 m=2 k2=0 h=.5 solvers=G
