a	python run.py k-L1.json scene=m Ls=.0625 n=4 loads=0,5 ; python run.py k-L2.json scene=m h=.5 Ls=.03125 n=4 loads=0,5
b	python run.py k-L3.json scene=m h=.33333333333 Ls=.02083333 n=4 loads=0,5 direct=cg
c	python run.py k-L4.json scene=m h=.25 Ls=.015625 n=3 loads=0,5 direct=cg
w	python run.py k-w3.json scene=m h=.5 wide=4 n=4 loads=0,5 ; python run.py k-w4.json scene=m h=.33333333333 wide=4 n=4 loads=0,5 direct=cg
s1	python run.py k-s4.json scene=m h=.33333333333 stride=1 n=4 loads=0,5 direct=cg
