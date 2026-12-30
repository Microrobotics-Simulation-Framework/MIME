r8trn-tA2	python ref3.py trnA_100_p.npz scene=trnA start=soft rho=100 d=0.025 g=1.16 hm=.24 dt=0.00625 T=.5 out=.025 && python ref3.py trnA_100_q.npz scene=trnA start=soft rho=100 d=0.0167 g=1.12 hm=.2 dt=0.0041666667 T=.5 out=.025
r8trn-tA3p	python ref3.py trnA_1000_p.npz scene=trnA start=soft rho=1000 d=0.0133 g=1.16 hm=.24 dt=0.0025 T=.5 out=.025
r8trn-tA3q	python ref3.py trnA_1000_q.npz scene=trnA start=soft rho=1000 d=0.0095 g=1.12 hm=.2 dt=0.0015625 T=.5 out=.025
r8trn-tB2	python ref3.py trnB_100_p.npz scene=trnB start=soft rho=100 d=0.025 g=1.16 hm=.24 dt=0.00625 T=.5 out=.025 && python ref3.py trnB_100_q.npz scene=trnB start=soft rho=100 d=0.0167 g=1.12 hm=.2 dt=0.0041666667 T=.5 out=.025
r8trn-tB3p	python ref3.py trnB_1000_p.npz scene=trnB start=soft rho=1000 d=0.0133 g=1.16 hm=.24 dt=0.0025 T=.5 out=.025
r8trn-tB3q	python ref3.py trnB_1000_q.npz scene=trnB start=soft rho=1000 d=0.0095 g=1.12 hm=.2 dt=0.0015625 T=.5 out=.025
r8trn-tf2	python ref3.py trnfloor_100_p.npz scene=trnfloor start=soft rho=100 d=0.025 g=1.16 hm=.24 dt=0.00625 T=.5 out=.025 && python ref3.py trnfloor_100_q.npz scene=trnfloor start=soft rho=100 d=0.0167 g=1.12 hm=.2 dt=0.0041666667 T=.5 out=.025
r8trn-tf3p	python ref3.py trnfloor_1000_p.npz scene=trnfloor start=soft rho=1000 d=0.0133 g=1.16 hm=.24 dt=0.0025 T=.5 out=.025
r8trn-tf3q	python ref3.py trnfloor_1000_q.npz scene=trnfloor start=soft rho=1000 d=0.0095 g=1.12 hm=.2 dt=0.0015625 T=.5 out=.025
