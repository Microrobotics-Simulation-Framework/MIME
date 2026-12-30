r8mis-m1	python box3.py d.npz scene=tiny start=soft rho=100 d=.00889 g=1.068 hm=.1067 dt=.00267 T=.5 out=.025 full=.5 && python run.py tiny-100-b m1.json T=.5 start=soft ref=d_full50000.npz
r8mis-m2	python box3.py p.npz scene=tiny start=soft rho=1000 d=.01 g=1.16 hm=.24 dt=.0015 T=.5 out=.025 full=.5 && python run.py tiny-1000-b m2.json T=.5 start=soft ref=p_full50000.npz
