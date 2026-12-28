b24	UNI_NQ=8 python runm.py out/out.json rho=100 m=100 tol=1e-9 its=24 dt=.05 T=.2
bn	UNI_NQ=8 python runm.py out/out.json rho=100 m=100 tol=3e-4 its=12 dt=.05 T=.2 ns=.1
f1	python feetcheck.py out/a.json .05
