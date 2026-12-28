r7box-r1	python box3.py tiny1000p.npz scene=tiny start=soft rho=1000 d=.01 g=1.16 hm=.24 dt=.0015 T=.6 out=.025 save=.05
r7box-r2	python box3.py tiny1000q.npz scene=tiny start=soft rho=1000 d=.006667 g=1.104 hm=.16 dt=.001 T=.6 out=.025 save=.05
r7box-r3	python box3.py tiny100b.npz scene=tiny start=soft rho=100 d=.02 g=1.16 hm=.24 dt=.006 T=.6 out=.025 save=.05 && python box3.py tiny100c.npz scene=tiny start=soft rho=100 d=.01333 g=1.104 hm=.16 dt=.004 T=.6 out=.025 save=.05
