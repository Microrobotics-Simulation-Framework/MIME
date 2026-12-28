b1	python sw.py scene=frb r=S,R,D,1,.25,.0625 rho=1,1000 dt=.1,.05 every=1
b2	python sw.py scene=frb r=S,R,D,1,.25,.0625 rho=10,100 dt=.1,.05 every=1
b3	python sw.py scene=frb r=S,R,D,1,.25,.0625 rho=100,1000 dt=.025
b4	python sw.py scene=frb r=D,.25,.0625 rho=100,1000 dt=.0125
p2	python sw.py scene=frp r=S,R,D,1,.25,.0625 rho=100,1000 dt=.1,.05
p3	python sw.py scene=frp r=S,R,D,1,.25,.0625 rho=100,1000 dt=.025
p4	python sw.py scene=frp r=D,.25,.0625 rho=100,1000 dt=.0125
nq	python sw.py scene=frb r=.25,1 rho=1000 dt=.05,.0125 nq=3,4,6,8,16
D2	python sw.py scene=st2,sud r=D d0=.0625 rho=1,100,1000 dt=.05,.025 every=1
