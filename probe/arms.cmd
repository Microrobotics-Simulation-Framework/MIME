p1	UNI_NQ=8 python runs.py out.json case=push rho=100 m=100 tol=1e-4 its=5 dt=.1
p2	UNI_NQ=8 python runs.py out.json case=push rho=100 m=100 tol=1e-4 its=5 dt=.05
p3	UNI_NQ=8 python runs.py out.json case=push rho=100 m=100 tol=1e-4 its=5 dt=.025
pe	UNI_NQ=8 python runs.py out.json case=push rho=100 m=100 tol=1e-4 its=5 dt=.1 share=1
pr	UNI_NQ=8 python runs.py out.json case=push rho=100 body=rigid tol=1e-4 its=5 dt=.1
p4	UNI_NQ=8 python runs.py out.json case=push rho=100 m=1e4 tol=1e-4 its=5 dt=.1
s1	UNI_NQ=8 python runs.py out.json rho=100 m=100 tol=1e-4 its=6 dt=.05
sr	UNI_NQ=8 python runs.py out.json rho=100 body=rigid tol=1e-4 its=6 dt=.05
s4	UNI_NQ=8 python runs.py out.json rho=100 m=1e4 tol=1e-4 its=6 dt=.05
z0	UNI_NQ=8 python runs.py out.json case=push m=100 rho=0 tol=1e-4 its=5
z6	UNI_NQ=8 python runs.py out.json case=push m=100 rho=1e-6 tol=1e-4 its=5
