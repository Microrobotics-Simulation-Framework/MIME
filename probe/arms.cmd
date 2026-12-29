r7hlf-g1	mkdir -p out && python box3.py out/tip-soft-100_b.npz scene=tip start=soft rho=100 T=.8 out=.025 d=.02 g=1.16 hm=.24 dt=.005 && python box3.py out/tip-soft-100_c.npz scene=tip start=soft rho=100 T=.8 out=.025 d=.013333 g=1.104 hm=.16 dt=.0033333
r7hlf-g2	mkdir -p out && python box3.py out/tip-soft-100_d.npz scene=tip start=soft rho=100 T=.8 out=.025 d=.008889 g=1.068 hm=.1067 dt=.0025
r7hlf-g3	timeout 220m python run.py tip-100-b g3.json T=.8 start=soft again=0 save=g3_state.npz
