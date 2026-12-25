g0	mkdir -p out && python cost.py out/g0.jsonl g.001 q=8,b=1 rho=.8,gamma=1,kappa=4,b=1 rho=1.6,gamma=2,kappa=8,b=1
g1	mkdir -p out && python cost.py out/g1.jsonl g.0001 q=8,b=1 rho=.8,gamma=1,kappa=4,b=1 rho=1.6,gamma=2,kappa=8,b=1
g2	mkdir -p out && python cost.py out/g2.jsonl g.00001 q=8,b=1 rho=.8,gamma=1,kappa=4,b=1 rho=1.6,gamma=2,kappa=8,b=1
p1	mkdir -p out && python cost.py out/p1.jsonl p1 rho=.8,gamma=1,kappa=4,b=1,face=1.6
p2	mkdir -p out && python cost.py out/p2.jsonl p2 rho=.8,gamma=1,kappa=4,b=1,face=1.6
p3	mkdir -p out && python cost.py out/p3.jsonl p3 rho=.8,gamma=1,kappa=4,b=1,face=1.6
p5	mkdir -p out && python cost.py out/p5.jsonl p5 rho=.8,gamma=1,kappa=4,b=1,face=1.6
m1	mkdir -p out && python cost.py out/m1.jsonl m1 rho=.8,gamma=1,kappa=4,b=1,face=1.6
m1c	mkdir -p out && python cost.py out/m1c.jsonl m1 q=8,b=1,face=1.6
m2	mkdir -p out && python cost.py out/m2.jsonl m2 rho=.8,gamma=1,kappa=4,b=1,face=1.6
m2c	mkdir -p out && python cost.py out/m2c.jsonl m2 q=8,b=1,face=1.6
m3	mkdir -p out && python cost.py out/m3.jsonl m3 rho=.8,gamma=1,kappa=4,b=1,face=1.6
m3c	mkdir -p out && python cost.py out/m3c.jsonl m3 q=8,b=1,face=1.6
t0	mkdir -p out && python cost.py out/t0.jsonl r11 rho=.8,gamma=1,kappa=4,b=1,edge=.25
t1	mkdir -p out && python cost.py out/t1.jsonl c_ball_0003 rho=.8,gamma=1,kappa=4,b=1,edge=.25
t2	mkdir -p out && python cost.py out/t2.jsonl capsule_001_0 rho=.8,gamma=1,kappa=4,b=1,edge=.25
t3	mkdir -p out && python cost.py out/t3.jsonl two_001_0 rho=.8,gamma=1,kappa=4,b=1,edge=.25
a0	mkdir -p out && python fool.py out/a0.json 300 320
a1	mkdir -p out && python fool.py out/a1.json 320 340
a2	mkdir -p out && python fool.py out/a2.json 340 360
a3	mkdir -p out && python fool.py out/a3.json 360 380
a4	mkdir -p out && python fool.py out/a4.json 380 400
a9	mkdir -p out && python fool.py out/a9.json 1100 1140
