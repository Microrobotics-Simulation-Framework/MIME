r8cub-t1	python lin.py t1a.json round h=.4 beta=0,25 n=3 nang=100 ; timeout 100m python lin.py t1b.json round h=.3333333333 beta=0,25 n=3 nang=100 ; true
r8cub-t2	python lin.py t2a.json round R=5 h=.45 beta=0,25 n=4 nang=80 ; timeout 100m python lin.py t2b.json round R=5 h=.4 beta=0,25 n=3 nang=80 ; true
