r2b	python join.py out.jsonl disc:0.1 r4 r5 r6 r7 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
r2d	python join.py out.jsonl disc:0.01 r11 r13 r17 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
n2b	python join.py out.jsonl notch:0.02 r0 r1 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
b2a	python join.py out.jsonl thin:0.05:4:0.3 r0 r1 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
b2b	python join.py out.jsonl thin:0.005:4:0.3 r0 r1 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=2
y10	python join.py out.jsonl disc:0.1 0.3@0 0.1@0 0.03@0 0.01@0 3e-3@0 1e-3@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1 y1=1
r1b	python join.py out.jsonl disc:0.1 r4 r5 r6 r7 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
r1c	python join.py out.jsonl disc:0.03 r2 r5 r7 3e-3@0 3e-4@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
r1d	python join.py out.jsonl disc:0.01 r11 r13 r17 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
n1a	python join.py out.jsonl notch:0.1 r0 r1 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
n1b	python join.py out.jsonl notch:0.02 r0 r1 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
b1a	python join.py out.jsonl thin:0.05:4:0.3 r0 r1 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
b1b	python join.py out.jsonl thin:0.005:4:0.3 r0 r1 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
c1	python join.py out.jsonl disc:0.01 T18,0,0.3,2.5 T18,0,1e-6,2.5 T18,0,1e-12,2.5 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
o1	python join.py out.jsonl disc:0.1 0.01@0.01 1e-3@0.001 1e-3@0.01 1e-4@0.01 1e-2@0.1 1e-3@0.1 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 tau=1
h4y	python join.py out.jsonl disc:0.1 0.3@0 3e-4@0 1e-6@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 Hc=4 y1=1
u0	python join.py out.jsonl disc:0.1 0.3@0 3e-4@0 r0 1e-6@0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 sb=0
nnf	python join.py out.jsonl disc:0.001 r0 rs=0,1e2,1e4,1e5,1e6,1e8 chain=1 nn=1 forms=S
v1	python join.py out.jsonl disc:0.1 3e-4@0 rs=1e4 forms=V exV=1 modes=tau,none
