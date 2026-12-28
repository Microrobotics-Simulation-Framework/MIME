turn-soft-100-pl	mkdir -p out && python box3.py out/turn-soft-100_p.npz scene=turn start=soft rho=100 d=0.01 g=1.16 hm=0.24 dt=0.001 T=1.6 out=.025
turn-soft-100-bl	mkdir -p out && python box3.py out/turn-soft-100_b.npz scene=turn start=soft rho=100 d=0.02 g=1.16 hm=0.24 dt=0.002 T=1.6 out=.025
turn-soft-10-bl	mkdir -p out && python box3.py out/turn-soft-10_b.npz scene=turn start=soft rho=10 d=0.02 g=1.16 hm=0.24 dt=0.002 T=1.6 out=.025
turn-soft-10-cl	mkdir -p out && python box3.py out/turn-soft-10_c.npz scene=turn start=soft rho=10 d=0.01333 g=1.104 hm=0.16 dt=0.001334 T=1.6 out=.025
straight-sudden-1000-ql	mkdir -p out && python box3.py out/straight-sudden-1000_q.npz scene=straight start=sudden rho=1000 d=0.006667 g=1.104 hm=0.16 dt=0.0004 T=.8 out=.025 first=0.00005
