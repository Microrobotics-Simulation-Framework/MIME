r7hlf-k1	mkdir -p out && python box3.py out/spin-soft-50_c.npz scene=spin start=soft rho=50 T=.8 out=.025 d=.013333 g=1.104 hm=.16 dt=.0016667 && python box3.py out/spin-soft-50_d.npz scene=spin start=soft rho=50 T=.8 out=.025 d=.008889 g=1.068 hm=.1067 dt=.0011111
r7hlf-k2	python run.py spin-50-b k2.json T=.8 start=soft again=0
r7hlf-k3	mkdir -p out && python box3.py out/lane-soft-200_c.npz scene=lane start=soft rho=200 T=1.2 out=.025 d=.01 g=1.104 hm=.16 dt=.002 && python box3.py out/lane-soft-200_d.npz scene=lane start=soft rho=200 T=1.2 out=.025 d=.006667 g=1.068 hm=.1067 dt=.0013333
r7hlf-k4	python run.py lane-200-b k4.json T=1.2 start=soft again=0
