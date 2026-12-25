s20	python join.py out.jsonl disc:0.1 0.3@0 0.1@0 0.03@0 0.01@0 3e-3@0 1e-3@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
y20	python join.py out.jsonl disc:0.1 0.3@0 0.1@0 0.03@0 0.01@0 3e-3@0 1e-3@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2 y1=1
s21	python join.py out.jsonl disc:0.1 3e-4@0 1e-4@0 1e-6@0 1e-8@0 1e-10@0 1e-12@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
y21	python join.py out.jsonl disc:0.1 3e-4@0 1e-4@0 1e-6@0 1e-8@0 1e-10@0 1e-12@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2 y1=1
r2a	python join.py out.jsonl disc:0.1 r0 r1 r2 r3 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
r2c	python join.py out.jsonl disc:0.03 r2 r5 r7 3e-3@0 3e-4@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
f2	python join.py out.jsonl disc:0.001 r0 r3 r5 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
n2a	python join.py out.jsonl notch:0.1 r0 r1 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
c2	python join.py out.jsonl disc:0.01 T18,0,0.3,2.5 T18,0,1e-6,2.5 T18,0,1e-12,2.5 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
o2	python join.py out.jsonl disc:0.1 0.01@0.01 1e-3@0.001 1e-3@0.01 1e-4@0.01 1e-2@0.1 1e-3@0.1 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
s10	python join.py out.jsonl disc:0.1 0.3@0 0.1@0 0.03@0 0.01@0 3e-3@0 1e-3@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
s11	python join.py out.jsonl disc:0.1 3e-4@0 1e-4@0 1e-6@0 1e-8@0 1e-10@0 1e-12@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
y11	python join.py out.jsonl disc:0.1 3e-4@0 1e-4@0 1e-6@0 1e-8@0 1e-10@0 1e-12@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1 y1=1
r1a	python join.py out.jsonl disc:0.1 r0 r1 r2 r3 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
f1	python join.py out.jsonl disc:0.001 r0 r3 r5 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
t4	python join.py out.jsonl disc:0.1 0.3@0 3e-4@0 r0 1e-6@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=4
h4	python join.py out.jsonl disc:0.1 0.3@0 3e-4@0 r0 1e-6@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 Hc=4
h10	python join.py out.jsonl disc:0.1 0.3@0 3e-4@0 r0 1e-6@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 Hc=10
nn	python join.py out.jsonl disc:0.1 0.3@0 3e-4@0 r0 1e-6@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 nn=1 forms=S
v0	python join.py out.jsonl disc:0.1 0.3@0 rs=1e4 forms=V exV=1 modes=tau,none
