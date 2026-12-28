straight-sudden-1000-c	mkdir -p out && python box3.py out/straight-sudden-1000_C.npz scene=straight start=sudden rho=1000 d=0.01333 g=1.104 hm=0.16 dt=0.0008 T=.8 out=.025 first=0.00005
straight-sudden-1000-pl	mkdir -p out && python box3.py out/straight-sudden-1000_p.npz scene=straight start=sudden rho=1000 d=0.01 g=1.16 hm=0.24 dt=0.0006 T=.8 out=.025 first=0.00005
free-soft-1000-a	mkdir -p out && python box3.py out/free-soft-1000_A.npz scene=free start=soft rho=1000 d=0.042 g=1.25 hm=0.36 dt=0.00168 T=1.6 out=.025 && python box3.py out/free-soft-1000_B.npz scene=free start=soft rho=1000 d=0.028 g=1.16 hm=0.24 dt=0.00112 T=1.6 out=.025
free-soft-1000-c	mkdir -p out && python box3.py out/free-soft-1000_C.npz scene=free start=soft rho=1000 d=0.01867 g=1.104 hm=0.16 dt=0.0007468 T=1.6 out=.025
free-soft-1-c	mkdir -p out && python box3.py out/free-soft-1_C.npz scene=free start=soft rho=1 d=0.02667 g=1.104 hm=0.16 dt=0.001067 T=1.6 out=.025
