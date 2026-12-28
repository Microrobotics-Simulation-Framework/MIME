a1	python -W ignore sfruns.py out.json T=.2 its=4 tol=1e-4
b1	python -W ignore sfruns.py out.json case=sheet half=.8,.05 T=.2 dt=.05 its=4 tol=1e-4
b3	python -W ignore sfruns.py out.json case=sheet half=.8,.05 T=.1 dt=.05 its=4 h=.5 tol=1e-4
b5	python -W ignore sfruns.py out.json case=sheet half=.8,.05 T=.2 dt=.025 its=4 tol=1e-4
z1	python -W ignore sfruns.py out.json case=sheet half=.8,.05 T=.1 dt=.05 its=4 rho=0 push=20
z2	python -W ignore sfruns.py out.json case=sheet half=.8,.05 T=.1 dt=.05 its=4 rho=1e-4 push=20
n1	python -W ignore sfruns.py out.json case=sheet half=.8,.05 T=.1 dt=.05 its=4 tol=1e-4 ns=.1
n2	python -W ignore sfruns.py out.json case=sheet half=.8,.05 T=.1 dt=.05 its=4 tol=1e-4 ns=.1 form=uni
