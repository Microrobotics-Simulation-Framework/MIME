r8trn-vAr	python ref3.py trnA_1000_r.npz scene=trnA start=soft rho=1000 d=0.0067 g=1.09 hm=0.15 dt=0.0005 T=.5 out=.025
r8trn-vBr	python ref3.py trnB_1000_r.npz scene=trnB start=soft rho=1000 d=0.0067 g=1.09 hm=0.15 dt=0.0005 T=.5 out=.025
r8trn-cf3	python run.py trnfloor-100-a trnfloor_100_0.json T=.5 start=soft again=1 skew=0 && python run.py trnfloor-100-a trnfloor_100_4.json T=.5 start=soft again=1 skew=.4
