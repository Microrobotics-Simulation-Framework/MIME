m12r	python run.py b-m1r.json scene=m h=1 al=0 ; python run.py b-m2r.json scene=m h=.66666666667 al=0
m3r	python run.py b-m3r.json scene=m h=.5 al=0 n=5 big=22000
m4r	python run.py b-m4r.json scene=m h=.33333333333 al=0 direct=cg n=4
Ur	python run.py b-mU1r.json scene=m h=1 al=0 tie=0 ; python run.py b-mU2r.json scene=m h=.66666666667 al=0 tie=0
U3r	python run.py b-mU3r.json scene=m h=.5 al=0 tie=0 n=4
m12m	python run.py b-m1m.json scene=m h=1 al=200 ; python run.py b-m2m.json scene=m h=.66666666667 al=200
m3m	python run.py b-m3m.json scene=m h=.5 al=200 n=5 big=22000
m4m	python run.py b-m4m.json scene=m h=.33333333333 al=200 direct=cg n=4
Um	python run.py b-mU1m.json scene=m h=1 al=200 tie=0 ; python run.py b-mU2m.json scene=m h=.66666666667 al=200 tie=0
U3m	python run.py b-mU3m.json scene=m h=.5 al=200 tie=0 n=4
S1m	python run.py b-S1m.json scene=S al=200
m12d	python run.py b-m1d.json scene=m h=1 al=4e4 ; python run.py b-m2d.json scene=m h=.66666666667 al=4e4
m3d	python run.py b-m3d.json scene=m h=.5 al=4e4 n=4 big=22000
Ud	python run.py b-mU1d.json scene=m h=1 al=4e4 tie=0 ; python run.py b-mU2d.json scene=m h=.66666666667 al=4e4 tie=0
U3d	python run.py b-mU3d.json scene=m h=.5 al=4e4 tie=0 n=4
S1d	python run.py b-S1d.json scene=S al=4e4
S2r	python run.py b-S2r.json scene=S h=.66666666667 direct=cg n=4
T	python run.py b-T1r.json scene=S turn=30 ; python run.py b-mT1r.json scene=m turn=30 ; python run.py b-mT2r.json scene=m h=.66666666667 turn=30
Td	python run.py b-T1d.json scene=S turn=30 al=4e4 n=4
P1	python run.py b-P1r.json scene=P ; python run.py b-p1r.json scene=p ; python run.py b-p2r.json scene=p h=.66666666667
p3	python run.py b-p3r.json scene=p h=.5 n=4 big=22000
Pd	python run.py b-P1d.json scene=P al=4e4 n=4
O	python run.py b-O0-1r.json scene=O0 ; python run.py b-O-1r.json scene=O ; python run.py b-O2-1r.json scene=O2
Od	python run.py b-O-1d.json scene=O al=1e4 n=4 ; python run.py b-O2-1d.json scene=O2 al=1e4 n=4
O2	python run.py b-O-2r.json scene=O h=.66666666667 n=4
B	python run.py b-BS1r.json scene=S fields=chi+film+lay ; python run.py b-BP1r.json scene=P fields=chi+film+lay
Bd	python run.py b-BS1d.json scene=S al=4e4 fields=chi+film+lay n=4
F	python run.py b-FS1r.json scene=S fields=chi+layf
Fd	python run.py b-FS1d.json scene=S al=4e4 fields=chi+layf n=4
Uref	python run.py b-US1r.json scene=S h=1 tie=0 steps=0 big=9000 ; python run.py b-US2r.json scene=S h=.66666666667 tie=0 steps=0 big=9000 ; python run.py b-US3r.json scene=S h=.5 tie=0 steps=0 big=9000
Uref4	python run.py b-US4r.json scene=S h=.33333333333 tie=0 steps=0 n=4 big=9000
Udref	python run.py b-US1d.json scene=S al=4e4 tie=0 steps=0 big=9000 ; python run.py b-US3d.json scene=S al=4e4 h=.5 tie=0 steps=0 n=4 big=9000
