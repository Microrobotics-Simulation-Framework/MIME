a	python sw.py scene=clo rho=1000 dt=.025 nq=10 trace=ride,pull kap=1,.5
b	python sw.py scene=clo rho=1000 dt=.025 nq=6,16 sub=1 kap=1 && python sw.py scene=clo rho=1000 dt=.0125 nq=10 kap=1
c	python sw.py scene=st2 rho=1000 dt=.025 trace=pull,ride kap=.5,1
