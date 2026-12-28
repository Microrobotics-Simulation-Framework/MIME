sm	python run.py s-m1.json scene=m h=1 n=4 loads=0,5 ; python run.py s-m2.json scene=m h=.66666666667 n=4 loads=0,5 ; python run.py s-m3.json scene=m h=.5 n=4 loads=0,5
sm4	python run.py s-m4.json scene=m h=.33333333333 n=4 loads=0,5 direct=cg
sp	python run.py s-p1.json scene=p h=1 n=4 loads=0,5 ; python run.py s-p2.json scene=p h=.66666666667 n=4 loads=0,5 ; python run.py s-p3.json scene=p h=.5 n=4 loads=0,5
sp4	python run.py s-p4.json scene=p h=.33333333333 n=4 loads=0,5 direct=cg
sS	python run.py s-S1.json scene=S n=4 loads=0,5 ; python run.py s-P1.json scene=P n=4 loads=0,5
sP2	python run.py s-P2.json scene=P h=.66666666667 n=4 loads=0,5 direct=cg
UU	python run.py s-US1-0.json scene=S h=1 al=0 tie=0 n=6 steps=0 big=9000 ; python run.py s-US1-4e4.json scene=S h=1 al=4e4 tie=0 n=6 steps=0 big=9000 ; python run.py s-US2-0.json scene=S h=.66666666667 al=0 tie=0 n=5 steps=0 big=9000 ; python run.py s-US2-4e4.json scene=S h=.66666666667 al=4e4 tie=0 n=5 steps=0 big=9000 ; python run.py s-US3-0.json scene=S h=.5 al=0 tie=0 n=5 steps=0 big=9000 ; python run.py s-US3-4e4.json scene=S h=.5 al=4e4 tie=0 n=5 steps=0 big=9000
Bt	python run.py s-Ot1.json scene=O0 h=1 n=4 steps=0 ; python run.py s-Ot2.json scene=O0 h=.66666666667 n=4 steps=0 ; python run.py s-Ot3.json scene=O0 h=.5 n=4 steps=0
Btd	python run.py s-Otd1.json scene=O0 h=1 al=1e4 n=4 steps=0 ; python run.py s-Otd2.json scene=O0 h=.66666666667 al=1e4 n=4 steps=0
Bu	python run.py s-Ou1-0.json scene=O0 h=1 al=0 tie=0 n=4 steps=0 big=9000 ; python run.py s-Ou1-1e4.json scene=O0 h=1 al=1e4 tie=0 n=4 steps=0 big=9000 ; python run.py s-Ou2-0.json scene=O0 h=.66666666667 al=0 tie=0 n=4 steps=0 big=9000 ; python run.py s-Ou2-1e4.json scene=O0 h=.66666666667 al=1e4 tie=0 n=4 steps=0 big=9000 ; python run.py s-Ou3-0.json scene=O0 h=.5 al=0 tie=0 n=4 steps=0 big=9000 ; python run.py s-Ou3-1e4.json scene=O0 h=.5 al=1e4 tie=0 n=4 steps=0 big=9000
