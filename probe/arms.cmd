t2d	python run.py b-t2d.json scene=t h=.66666666667 n=4 al=4e4
q2d	python run.py b-q2d.json scene=q h=.66666666667 n=4 al=4e4
q3d	python run.py b-q3d.json scene=q h=.5 n=4 al=4e4
long	python run.py b-long1r.json scene=long h=1 n=4
longd	python run.py b-long1d.json scene=long h=1 n=3 al=4e4
rodd	python run.py b-rod1d.json scene=rod h=1 n=3 al=4e4
rod2	python run.py b-rod2r.json scene=rod h=.66666666667 n=4
rod3	python run.py b-rod3r.json scene=rod h=.5 n=4
rodx	python run.py b-rod1x5.json scene=rod h=1 n=6 ; python run.py b-rod1x11.json scene=rod h=1 n=4 ridge=1e-11 ; python run.py b-rod1x7.json scene=rod h=1 n=4 ridge=1e-7 ; python run.py b-rod1e6.json scene=rod h=1 n=4 eps=1e-6
ringd	python run.py b-ring1d.json scene=ring h=1 n=3 al=4e4
turnd	python run.py b-turn1d.json scene=t h=1 n=3 al=4e4 turn=35
t1m	python run.py b-t1m.json scene=t h=1 n=3 al=1e6
t2c	python run.py b-t2ru.json scene=t h=.66666666667 n=4 tie=0 ; python run.py b-t2rf.json scene=t h=.66666666667 n=4 by=field
two2	python run.py b-two2r.json scene=two h=.66666666667 n=4
twod	python run.py b-two1d.json scene=two h=1 n=3 al=4e4
