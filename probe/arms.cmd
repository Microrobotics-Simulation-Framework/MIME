r13	mkdir -p out && python cost.py out/r13.jsonl r13 rho=.8,gamma=1,kappa=4,b=1,edge=.25
r23	mkdir -p out && python cost.py out/r23.jsonl r23 rho=.8,gamma=1,kappa=4,b=1,edge=.25
f31	mkdir -p out && python cost.py out/f31.jsonl f31 rho=.8,gamma=1,kappa=4,b=1,edge=.25
f42	mkdir -p out && python cost.py out/f42.jsonl f42 rho=.8,gamma=1,kappa=4,b=1,edge=.25
p1	mkdir -p out && python cost.py out/p1.jsonl p1 rho=.8,gamma=1,kappa=4,b=1,edge=1
ebox0010	mkdir -p out && python cost.py out/ebox0010.jsonl box_001_0 rho=.8,gamma=1,kappa=4,b=1,edge=1 rho=.8,gamma=1,kappa=4,b=1,edge=.5 rho=.8,gamma=1,kappa=4,b=1,edge=.125 rho=1.6,gamma=1,kappa=4,b=1,edge=.5
ebox011	mkdir -p out && python cost.py out/ebox011.jsonl box_01_1 rho=.8,gamma=1,kappa=4,b=1,edge=1 rho=.8,gamma=1,kappa=4,b=1,edge=.5 rho=.8,gamma=1,kappa=4,b=1,edge=.125 rho=1.6,gamma=1,kappa=4,b=1,edge=.5
vcball0003	mkdir -p out && python cost.py out/vcball0003.jsonl c_ball_0003 blind=1,q=16,b=1,drv=.5,tmax=3000,wmax=8000
vcapsule0010	mkdir -p out && python cost.py out/vcapsule0010.jsonl capsule_001_0 blind=1,q=16,b=1,drv=.5,tmax=3000,wmax=8000
vtwo0010	mkdir -p out && python cost.py out/vtwo0010.jsonl two_001_0 blind=1,q=16,b=1,drv=.5,tmax=3000,wmax=8000
vbox0010	mkdir -p out && python cost.py out/vbox0010.jsonl box_001_0 blind=1,q=16,b=1,drv=.5,tmax=3000,wmax=8000
vc2cappar001	mkdir -p out && python cost.py out/vc2cappar001.jsonl c_2cap_par_001 blind=1,q=16,b=1,drv=.5,tmax=3000,wmax=8000
