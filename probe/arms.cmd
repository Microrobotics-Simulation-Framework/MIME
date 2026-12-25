l2r0	python run.py l2r0.json lat=1 th=0 tol=1e-5 dt0=.005 grow_t=1.25 dtmax=.2 tend=2.1 budget=2900 log=1 grow=.3 kap=2 rot=0
l2r1	python run.py l2r1.json lat=1 th=0 tol=1e-5 dt0=.005 grow_t=1.25 dtmax=.2 tend=2.1 budget=2900 log=1 grow=.3 kap=2 rot=0.384
l4r0	python run.py l4r0.json lat=1 th=0 tol=1e-5 dt0=.005 grow_t=1.25 dtmax=.2 tend=2.1 budget=2900 log=1 grow=.3 kap=4 rot=0
l4r1	python run.py l4r1.json lat=1 th=0 tol=1e-5 dt0=.005 grow_t=1.25 dtmax=.2 tend=2.1 budget=2900 log=1 grow=.3 kap=4 rot=0.384
lh2r1	python run.py lh2r1.json lat=1 th=0 tol=1e-5 dt0=.005 grow_t=1.25 dtmax=.2 tend=2.1 budget=2900 log=1 grow=.3 bR=.05 kap=2 rot=.384
lh4r1	python run.py lh4r1.json lat=1 th=0 tol=1e-5 dt0=.005 grow_t=1.25 dtmax=.2 tend=2.1 budget=2900 log=1 grow=.3 bR=.05 kap=4 rot=.384
lh2r0	python run.py lh2r0.json lat=1 th=0 tol=1e-5 dt0=.005 grow_t=1.25 dtmax=.2 tend=2.1 budget=2900 log=1 grow=.3 bR=.05 kap=2
lbig	python run.py lbig.json lat=1 th=0 tol=1e-5 dt0=.005 grow_t=1.25 dtmax=.2 tend=2.1 budget=2900 log=1 grow=.3 kap=2 rot=.384 grow_t=2 dtmax=9 tend=20
lop1	python run.py lop1.json lat=1 th=0 tol=1e-5 dt0=.005 grow_t=1.25 dtmax=.2 tend=2.1 budget=2900 log=1 grow=.3 bR=.1 kap=2 rot=.384 release=2 dtmax=.3 dtev=.1 gopen=11
lsl	python run.py lsl.json lat=1 th=0 tol=1e-5 dt0=.005 grow_t=1.25 dtmax=.2 tend=2.1 budget=2900 log=1 grow=.3 kap=2 side=.01 sidet=2 tend=2.5 dtev=.1
