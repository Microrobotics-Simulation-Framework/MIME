d1	python -W ignore run3.py roll-100-0.1-1-None-1000 lev=1 n=6 tag=D1
d2	EDGE=.012 python truth2.py roll-100-0.1-1-None-1000 3:200e3,3:400e3
i1	for d in 1e-6 1e-5 1e-4; do python -W ignore run3.py sheet-100-0.1-0-None-0 lev=1 n=6 drop=$d tag=drop$d; done
i2	for d in 1e-6 1e-4; do python -W ignore run3.py roll-100-0.1-0.7-None-0 lev=1.3 n=5 drop=$d tag=sdrop$d; done
i3	python -W ignore run3.py roll-1-0.1-0.7-None-0 h=2/3 lev=1.3 n=6 tag=P2h23
