w1	python sw.py scene=wa05,wa2 trace=pull,pull1 rho=100 dt=.05 every=1
w2	python sw.py scene=st05,st2 r=.25,.0625 rho=100,1000 dt=.05 every=1
le	python sw.py scene=lea r=.25 rho=100,1000 dt=.1,.05
z0	python sw.py scene=lea,mov,two,sud r=.25 rho=0 dt=.05 every=1
