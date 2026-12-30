r8cub-q1	for r in 1e-12 1e-14 1e-15 ; do python lin.py q1_$r.json round h=.5 beta=0,25 ridge=$r ; done ; for r in 1e-12 1e-15 ; do python lin.py q1c_$r.json cube h=.6666666667 beta=0,25 ridge=$r ; done ; true
r8cub-q2	python lin.py q2a.json round h=.6666666667,.5 beta=0,25 nang=100 ; python lin.py q2b.json round h=.6666666667,.5 beta=0,25,2667 n=5 nang=60 ; true
r8cub-q3	python lin.py q3a.json round h=.6666666667,.5 beta=0,25,2667 n=5 nang=100 ; python lin.py q3b.json round h=.6666666667,.5 beta=0,25 n=3 nang=100 ntet=6 ; true
r8cub-q4	python lin.py q4a.json round h=1,.8 beta=0,25,443,2667 n=5 nang=100 ; python lin.py q4b.json round h=1 beta=0,25 n=6 nang=140 ; true
