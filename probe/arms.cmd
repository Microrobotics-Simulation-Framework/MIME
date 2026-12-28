s	python flow.py out.json scene=str rho=100 dt=.1 T=.3
lM1	python flow.py out.json scene=lea rho=100 dt=.1
lM2	python flow.py out.json scene=lea rho=100 dt=.05
lM3	python flow.py out.json scene=lea rho=100 dt=.025
lF1	python flow.py out.json scene=lea rho=100 dt=.1 form=F
lF2	python flow.py out.json scene=lea rho=100 dt=.05 form=F
lF3	python flow.py out.json scene=lea rho=100 dt=.025 form=F
z0	python flow.py out.json scene=lea rho=0 dt=.1 T=.3
z6	python flow.py out.json scene=lea rho=1e-6 dt=.1 T=.3
fM	python flow.py out.json scene=frb rho=1000 dt=.1
fM2	python flow.py out.json scene=frb rho=1000 dt=.05
fF	python flow.py out.json scene=frb rho=1000 dt=.1 form=F
bk1	python block.py out.json m=10,1e3 r=N1,L1,M1,M.0625 st=1.2
bk2	python block.py out.json m=1e4,1e6 r=N1,L1,M1,M.0625 st=1.002
