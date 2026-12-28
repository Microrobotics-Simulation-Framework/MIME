bk1	python block.py out.json m=10,1e3 r=N1,M1,M.0625 st=1.2
bk2	python block.py out.json m=1e4,1e6 r=N1,M1,M.0625 st=1.002
bk3	python block.py out.json m=10,1e3 r=N1,M1,M.0625 st=1.2 kind=stiff n=200,400
m2	python runs.py out.json m=100 tol=1e-6 T=.3
m2i1	python runs.py out.json m=100 its=1 T=.3
m2i2	python runs.py out.json m=100 its=2 T=.3
m4	python runs.py out.json m=1e4 tol=1e-6 T=.3
