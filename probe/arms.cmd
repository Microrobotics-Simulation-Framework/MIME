a0	python -W ignore run3.py sheet-100-0.1-0-None-0 lev=.7 n=4 tag=f4; python -W ignore run3.py sheet-100-0.1-0-None-0 lev=1 n=5 tag=f5
a1	python -W ignore run3.py roll-100-0.1-1-None-0 lev=.7 n=4 tag=r4; python -W ignore run3.py roll-100-0.1-1-None-0 lev=1 n=5 tag=r5
a2	python -W ignore run3.py roll-100-0.1-1-None-0 lev=.7 n=4 loc=1 tag=r4loc
a3	python -W ignore run3.py roll-100-0.1-1-None-0 lev=.7 n=4 pw=5 tag=r4pw5
a4	python -W ignore run3.py roll-1e4-0.1-0.7-None-0 lev=.7 n=4 tag=s4; python -W ignore run3.py roll-1e4-0.1-0.7-None-0 lev=1 n=5 tag=s5
t1	for r in 1 1e4; do EDGE=.012 python truth2.py roll-$r-0.1-1-None-0 2:200e3,3:350e3; done
t2	for r in 1 100 1e4; do EDGE=.012 python truth2.py roll-$r-0.1-0.7-None-0 2:200e3,3:350e3; done
t3	EDGE=.012 SUF=x python truth2.py roll-100-0.1-1-None-0 3:450e3
c1	python -W ignore soft3.py roll-100-0.1-1-None-0; python -W ignore soft3.py roll-100-0.1-0.7-None-0
