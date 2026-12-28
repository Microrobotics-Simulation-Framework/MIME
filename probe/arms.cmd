a1	python sub.py out.json spread=.1
a2	python sub.py out.json spread=.1 dt=.05
a3	python sub.py out.json spread=.1 dt=.025 hc=.125
b1	python sub.py out.json spread=.01
b2	python sub.py out.json spread=.01 hc=.125
c1	python sub.py out.json spread=.001
c2	python sub.py out.json spread=.001 hc=.125
d1	python sub.py out.json spread=0 laws=quad,mix,point
d2	python sub.py out.json spread=0 hc=.125 laws=quad,mix,point
z0	python sub.py out.json spread=.01 rho=0
z6	python sub.py out.json spread=.01 rho=1e-6
