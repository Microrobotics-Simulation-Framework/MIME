w1	python itr.py out/r.json scene=straight-mid-b org=-.43,-.37,-.31 kind=B:1 m=2 k2=0 solvers=G wide=1
w66	python itr.py out/r.json scene=straight-mid-b org=-.43,-.37,-.31 kind=B:1 m=2 k2=0 h=.6666666667 solvers=G wide=1
b2z	python itr.py out/r.json scene=straight-mid-b org=-.43,-.37,-.31 kind=B:2 m=1 k2=0 solvers=G
b2d	python itr.py out/r.json scene=straight-mid-b org=-.43,-.37,-.31 kind=B:2 m=1 k2=10000 solvers=G
b2z66	python itr.py out/r.json scene=straight-mid-b org=-.43,-.37,-.31 kind=B:2 m=1 k2=0 h=.6666666667 solvers=G
