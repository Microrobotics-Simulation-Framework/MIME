r1	python runs.py out.json body=rigid tol=1e-5
r2	python runs.py out.json body=rigid tol=1e-5 dt=.05
r3	python runs.py out.json body=rigid tol=1e-5 dt=.025
m1	python runs.py out.json m=100 tol=1e-5
m2	python runs.py out.json m=100 tol=1e-5 dt=.05
m3	python runs.py out.json m=100 tol=1e-5 dt=.025
