M1	python flow.py out.json scene=lea rho=100 dt=.1
M2	python flow.py out.json scene=lea rho=100 dt=.05
M3	python flow.py out.json scene=lea rho=100 dt=.025
N1	python flow.py out.json scene=lea rho=100 dt=.1 form=M2
N2	python flow.py out.json scene=lea rho=100 dt=.05 form=M2
N3	python flow.py out.json scene=lea rho=100 dt=.025 form=M2
P1	python flow.py out.json scene=lea rho=1000 dt=.05
P2	python flow.py out.json scene=lea rho=1000 dt=.025
Q1	python flow.py out.json scene=lea rho=1000 dt=.05 form=M2
Q2	python flow.py out.json scene=lea rho=1000 dt=.025 form=M2
f1	python flow.py out.json scene=frb rho=1000 dt=.1 form=M2
f2	python flow.py out.json scene=frb rho=1000 dt=.05 form=M2
f3	python flow.py out.json scene=frb rho=1000 dt=.025 form=M2
f4	python flow.py out.json scene=frb rho=1000 dt=.025
