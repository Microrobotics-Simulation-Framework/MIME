r7box-s6	python run.py tinyturn-100-b s6.json T=.5 start=soft
r7box-s7	python run.py tinyturn-100-b s7.json T=.5 start=soft skew=.4
r7box-r6	python box3.py tinyturn100b.npz scene=tinyturn start=soft rho=100 d=.02 g=1.16 hm=.24 dt=.006 T=.6 out=.025 save=.05 && python box3.py tinyturn100c.npz scene=tinyturn start=soft rho=100 d=.01333 g=1.104 hm=.16 dt=.004 T=.6 out=.025 save=.05
