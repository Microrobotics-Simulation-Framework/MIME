t1	python run.py a-t1r.json scene=t h=1 n=4 ; python run.py a-t1r5.json scene=t h=1 n=5 steps=0 ; python run.py a-t1ru.json scene=t h=1 n=4 tie=0 ; python run.py a-t1rf.json scene=t h=1 n=4 by=field
q1	python run.py a-q1r.json scene=q h=1 n=4 ; python run.py a-q1r5.json scene=q h=1 n=5 steps=0 ; python run.py a-q1ru.json scene=q h=1 n=4 tie=0 ; python run.py a-q1rf.json scene=q h=1 n=4 by=field
t2	python run.py a-t2r.json scene=t h=.66666666667 n=4
q2	python run.py a-q2r.json scene=q h=.66666666667 n=4
t3	python run.py a-t3r.json scene=t h=.5 n=4
q3	python run.py a-q3r.json scene=q h=.5 n=4
t1d	python run.py a-t1d.json scene=t h=1 n=4 al=4e4
q1d	python run.py a-q1d.json scene=q h=1 n=4 al=4e4
two	python run.py a-two1r.json scene=two h=1 n=4
ring	python run.py a-ring1r.json scene=ring h=1 n=4
rod	python run.py a-rod1r.json scene=rod h=1 n=4
turn	python run.py a-turn1r.json scene=t h=1 n=4 turn=35
