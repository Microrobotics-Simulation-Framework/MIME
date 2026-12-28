p1	for r in 1 100; do python -W ignore run3.py roll-$r-0.1-0.7-None-0 lev=1.3 n=5 tag=P2-$r; done
p2	python -W ignore run3.py roll-1e4-0.1-0.7-None-0 lev=1.3 n=5 tag=P2-1e4
p3	python -W ignore run3.py roll-100-0.1-0.7-None-0 lev=1.3 n=6 tag=P2n6
p4	python -W ignore run3.py roll-100-0.1-1-None-0 lev=1.3 n=5 tag=P2-r1
p5	python -W ignore run3.py roll-1e4-0.1-0.7-0.1-0 lev=1.3 n=5 tag=P2-floor
p6	python -W ignore run3.py roll-100-0.1-0.7-None-0 lev=1.3 n=5 part=1.4 tag=P3-100
p7	python -W ignore run3.py sheet-100-0.1-0-None-0 lev=1.3 n=5 tag=P2-flat
