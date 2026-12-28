r	python runs.py out.json body=rigid tol=1e-5
r2	python runs.py out.json body=rigid tol=1e-5 dt=.05
m2	python runs.py out.json m=100 tol=1e-5
m4	python runs.py out.json m=1e4 tol=1e-5
m6	python runs.py out.json m=1e6 tol=1e-5
m4b	python runs.py out.json m=1e4 tol=1e-5 dt=.05
m2i1	python runs.py out.json m=100 its=1
pr	python runs.py out.json case=push body=rigid rho=100 tol=1e-5
p2	python runs.py out.json case=push m=100 rho=100 tol=1e-5 ns=.1
p4	python runs.py out.json case=push m=1e4 rho=100 tol=1e-5
z0	python runs.py out.json case=push m=100 rho=0 tol=1e-5
z6	python runs.py out.json case=push m=100 rho=1e-6 tol=1e-5
me	python runs.py out.json body=melt m=100 r=5 tol=1e-5
