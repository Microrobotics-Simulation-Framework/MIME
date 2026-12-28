a0	for r in 1 100; do python -W ignore run3.py sheet-$r-0.1-0-None-0 lev=1.3 n=5; done
a1	for r in 1e4; do python -W ignore run3.py sheet-10000-0.1-0-None-0 lev=1.3 n=5; done; python -W ignore run3.py sheet-100-0.1-0-None-0 lev=1.3 n=6 tag=f6
a2	for r in 1 100; do python -W ignore run3.py sheet-$r-0.1-3.0-None-0 lev=1.3 n=5; done
a3	python -W ignore run3.py sheet-10000-0.1-3.0-None-0 lev=1.3 n=5; python -W ignore run3.py sheet-10000-0.1-3.0-None-0 lev=1.3 n=5 loc=1 tag=b3loc
a4	for r in 1 1e4; do python -W ignore run3.py roll-$r-0.1-1-None-0 lev=1.3 n=5; done
a5	python -W ignore run3.py roll-1e4-0.1-1-None-0 lev=1.3 n=5 loc=1 tag=r1e4loc; python -W ignore run3.py roll-100-0.1-1-None-0 lev=1.3 n=6 tag=r6
a6	for r in 1 100 1e4; do python -W ignore run3.py roll-$r-0.1-0.7-None-0 lev=1.3 n=5; done
a7	python -W ignore run3.py roll-1e4-0.1-0.7-None-0 lev=1.3 n=5 loc=1 tag=s1e4loc; python -W ignore run3.py roll-1e4-0.1-0.7-None-0 lev=1.3 n=6 tag=s6
c1	python -W ignore soft3.py roll-100-0.1-0.7-None-0
c2	python -W ignore soft3.py roll-100-0.1-1-None-0 h=.5 top=5
c3	python -W ignore soft3.py curl-100-0.1-0.9-0
