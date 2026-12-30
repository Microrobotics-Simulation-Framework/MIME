r8cub-b1	timeout 155m sh -c "python run.py round-50-.03125 b50wc.json T=.6 start=soft again=0 ; python run.py round-50-.015625 b50wd.json T=.6 start=soft again=0" ; true
r8cub-b2	timeout 155m sh -c "python run.py round-50-.03125 b50tc.json T=.6 start=soft h=.6666666667 again=0" ; true
r8cub-b3	timeout 155m sh -c "python run.py round-50-.03125 b50hc.json T=.6 start=soft h=.5 again=0" ; true
r8cub-b4	python axi.py axa.npz room=ball R=3 z0=-.8 rho=50 path=soft n=48 m=32 dt=.0025 T=.6 out=.015625 ; python axi.py axb.npz room=ball R=3 z0=-.8 rho=50 path=soft n=48 m=32 dt=.005 T=.6 out=.015625 ; python axi.py axc.npz room=ball R=3 z0=-.8 rho=50 path=soft n=32 m=22 dt=.0025 T=.6 out=.015625 ; true
r8cub-s6	python lin.py s6a.json round R=5 h=1,.8,.6666666667 beta=0,25,443 n=4 nang=80 ; true
r8cub-s7	python lin.py s7a.json round R=5 h=.55 beta=0,25,443 n=4 nang=80 ; true
