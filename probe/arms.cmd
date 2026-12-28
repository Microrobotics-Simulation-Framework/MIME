bd	UNI_NQ=8 python runm.py out/out.json rho=100 m=100 tol=3e-4 its=12 dt=.025 T=.2
b3h	UNI_NQ=8 python runm.py out/out.json rho=100 m=300 tol=3e-4 its=12 dt=.05 T=.2
b1k	UNI_NQ=8 python runm.py out/out.json rho=100 m=1000 tol=3e-4 its=12 dt=.05 T=.2
r0	UNI_NQ=8 python runm.py out/out.json rho=100 m=10000 tol=1e-12 its=3 dt=.05 T=.1 case=push load=0,0
nr	UNI_NQ=8 timeout 12600 python scf.py out/out.json case=wallbar law=nameR T=.25
sr	UNI_NQ=8 timeout 12600 python scf.py out/out.json case=wallbar law=springR T=.25
