e1	python sw.py scene=str,mov rho=1000,100 dt=.025 h=.5
e2	python sw.py scene=spb,sud rho=1000,100 dt=.025 h=.5
e3	python sw.py scene=str,mov,spb rho=1000 dt=.025 off=.12/.71
e4	python sw.py scene=str,mov rho=.01,1 dt=.05
e5	python sw.py scene=mov,spb rho=1000 dt=.0125
