r7box-s4	python run.py tinyturn-1000-b s4.json T=.5 start=soft save=1
r7box-s5	python run.py tinyturn-1000-b s5.json T=.5 start=soft save=1 skew=.4
r7box-r5	python box3.py tinyturn1000p.npz scene=tinyturn start=soft rho=1000 d=.01 g=1.16 hm=.24 dt=.0015 T=.6 out=.025 save=.05 && python box3.py tinyturn1000q.npz scene=tinyturn start=soft rho=1000 d=.006667 g=1.104 hm=.16 dt=.001 T=.6 out=.025 save=.05
r7box-r7	python box3.py tiny100d.npz scene=tiny start=soft rho=100 d=.00889 g=1.068 hm=.1067 dt=.00267 T=.6 out=.025 save=.05
