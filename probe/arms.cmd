y0a	python sel.py out.jsonl disc:0.1 0.3@0 0.01@0 3e-4@0 d=0.5 y1=1
y0b	python sel.py out.jsonl disc:0.1 1e-6@0 1e-8@0 d=0.5 y1=1
y1a	python sel.py out.jsonl disc:0.1 0.3@0 0.01@0 3e-4@0 d=1.5 y1=1
y1b	python sel.py out.jsonl disc:0.1 1e-6@0 1e-8@0 d=1.5 y1=1
z0	python sel.py out.jsonl disc:0.1 1e-10@0 1e-12@0 d=0.5
z1	python sel.py out.jsonl disc:0.1 1e-10@0 1e-12@0 d=0.5 y1=1
c0	python sel.py out.jsonl disc:0.01 T18,0,0.3,2.5 T18,0,1e-6,2.5 T18,0,1e-12,2.5 d=0.5
n0	python sel.py out.jsonl notch:0.1 r0 r1 d=0.5
n1	python sel.py out.jsonl notch:0.02 r0 r1 d=0.5
b0	python sel.py out.jsonl thin:0.05:4:0.3 r0 r1 d=0.5
b1	python sel.py out.jsonl thin:0.005:4:0.3 r0 r1 d=0.5
k0	python sel.py out.jsonl disc:0.1 r0 d=0.5 stiff=1e3 where=far
k1	python sel.py out.jsonl disc:0.1 r0 d=0.5 stiff=1e6 where=far
k2	python sel.py out.jsonl disc:0.1 r0 d=0.5 stiff=1e-3 where=far
k3	python sel.py out.jsonl disc:0.1 r0 d=0.5 stiff=1e6 where=near
k4	python sel.py out.jsonl disc:0.1 r0 d=0.5 stiff=1e-6 where=far
k5	python sel.py out.jsonl disc:0.1 r0 d=0.5 stiff=1e9 where=far
o0	python sel.py out.jsonl disc:0.1 0.01@0.01 1e-3@0.001 1e-3@0.01 d=0.5
r2	python sel.py out.jsonl disc:0.03 r2 r5 r7 d=0.5
r3	python sel.py out.jsonl disc:0.01 r11 r13 r17 d=0.5
