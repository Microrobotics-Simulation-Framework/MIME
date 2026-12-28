fd	python run.py out/r.json do=march steps=6 scene=straight-dense-c org=-.43,-.37,-.31 kinds=F
fl	python run.py out/r.json do=march steps=6 scene=slant-dense-c org=-.43,-.37,-.31 kinds=F
fm	python run.py out/r.json do=march steps=6 scene=straight-mid-b org=-.43,-.37,-.31 kinds=F
ft	python run.py out/r.json do=march steps=6 scene=turned-mid-b org=-.43,-.37,-.31 kinds=F
ad	python run.py out/r.json do=march steps=6 scene=straight-dense-c org=-.43,-.37,-.31 kinds=A:2
pf9	python run.py out/r.json room=box:8,6,6 body=box:1,.8,.05 c=2.45,3.07,2.9 org=-.43,-.37,-.31 kinds=F k2=0,200 n=9
pb9	python run.py out/r.json room=box:8,6,6 body=box:1,.8,.05 c=2.45,3.07,2.9 org=-.43,-.37,-.31 kinds=B:1 m=2 k2=0,200 n=9
