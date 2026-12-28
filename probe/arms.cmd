o1	python -W ignore soft3.py roll-100-0.1-0.7-None-0 h=.5 top=6
o2	python -W ignore soft3.py roll-100-0.1-1-None-0 w=.5; python -W ignore soft3.py roll-100-0.1-0.7-None-0 w=.5
o3	python -W ignore soft3.py roll-1e4-0.1-1-None-0 h=.5 top=6; python -W ignore soft3.py roll-1e4-0.1-0.7-None-0 h=.5 top=6
g1	python -W ignore run3.py roll-100-0.1-1-0.1-0 lev=1.3 n=5
g2	python -W ignore run3.py roll-1e4-0.1-0.7-0.1-0 lev=1.3 n=5
h1	python -W ignore run3.py roll-100-0.1-0.7-None-0 h=2/3 lev=1.3 n=5
h2	python -W ignore run3.py roll-1e4-0.1-1-None-0 h=2/3 lev=1.3 n=5
l1	EDGE=.012 python truth2.py long-100-0.1-1-2-0 2:180e3,3:300e3; EDGE=.012 python truth2.py long-100-0.1-1-4-0 2:180e3,3:300e3
l2	python -W ignore run3.py long-100-0.1-1-2-0 lev=1 n=6
l3	python -W ignore run3.py long-100-0.1-1-4-0 lev=1 n=6
u1	EDGE=.012 python truth2.py roll-100-0.1-1-0.1-0 2:200e3,3:350e3; EDGE=.012 python truth2.py roll-1e4-0.1-0.7-0.1-0 2:200e3,3:350e3
