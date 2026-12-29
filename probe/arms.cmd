r7hlf-n1	timeout 140m python run.py spin-200-b n1.json T=.6 start=soft again=0 h=.6666666667
r7hlf-n2	timeout 140m python run.py lane-200-b n2.json T=.8 start=soft again=0 h=.6666666667
r7hlf-n3	mkdir -p out && python box3.py out/spin-soft-200_c.npz scene=spin start=soft rho=200 T=.6 out=.025 d=.01 g=1.104 hm=.16 dt=.00125 && python box3.py out/spin-soft-200_d.npz scene=spin start=soft rho=200 T=.6 out=.025 d=.006667 g=1.068 hm=.1067 dt=.00083333
r7hlf-n4	python run.py spin-200-b n4.json T=.6 start=soft again=0
