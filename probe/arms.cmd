a0	python one.py out.jsonl disc:0.1 r0 r1 r2 r3 r4 r5
a1	python one.py out.jsonl disc:0.1 r6 r7 r8 r9 r10 r11
a2	python one.py out.jsonl disc:0.1 r12 r13 r14 r15 r16 r17
a3	python one.py out.jsonl disc:0.1 r18 r19 r20 r21 r22 r23
b0	python one.py out.jsonl disc:0.03 r0 r1 r2 r3 r4 r5
b1	python one.py out.jsonl disc:0.03 r6 r7 r8 r9 r10 r11
b2	python one.py out.jsonl disc:0.03 r12 r13 r14 r15 r16 r17
b3	python one.py out.jsonl disc:0.03 r18 r19 r20 r21 r22 r23
c0	python one.py out.jsonl disc:0.01 r0 r1 r2 r3 r4 r5
c1	python one.py out.jsonl disc:0.01 r6 r7 r8 r9 r10 r11
c2	python one.py out.jsonl disc:0.01 r12 r13 r14 r15 r16 r17
c3	python one.py out.jsonl disc:0.01 r18 r19 r20 r21 r22 r23
d	python one.py out.jsonl disc:0.001 r0 r1 r2 r3 r4 r5
tc	python one.py out.jsonl disc:0.01 T18,0,0.3,2.5 T18,0,1e-3,2.5 T18,0,1e-6,2.5 T18,0,1e-9,2.5 T18,0,1e-12,2.5
tn	python one.py out.jsonl notch:1.5 T0,9,0.3,-2.0 T0,9,1e-3,-2.0 T0,9,1e-6,-2.0 T0,9,1e-9,-2.0 T0,9,1e-12,-2.0
tm	python one.py out.jsonl notch:0.5 T0,9,0.3,-2.0 T0,9,1e-3,-2.0 T0,9,1e-6,-2.0 T0,9,1e-9,-2.0 T0,9,1e-12,-2.0
sa	python one.py out.jsonl disc:0.1 0.3@0 0.1@0 0.03@0 0.01@0
sb	python one.py out.jsonl disc:0.1 1e-3@0 1e-4@0 1e-6@0 1e-8@0
sc	python one.py out.jsonl disc:0.1 0.01@0.01 0.01@0.05 1e-3@0.001 1e-3@0.01
th	python one.py out.jsonl thin:0.05:4:0.3 r0 r1 r2 r3
ti	python one.py out.jsonl thin:0.005:4:0.3 r0 r1 r2 r3
nn	python one.py out.jsonl notch:0.1 r0 r1 r2 r3
kp	python one.py out.jsonl disc:0.1 r0 r1 stiff=1e3
np	python one.py out.jsonl disc:0.1 r0 r1 stiff=1e3 where=near
kq	python one.py out.jsonl disc:0.1 r0 r1 stiff=1e6
nq	python one.py out.jsonl disc:0.1 r0 r1 stiff=1e6 where=near
ks	python one.py out.jsonl disc:0.1 r0 r1 stiff=1e-3
ns	python one.py out.jsonl disc:0.1 r0 r1 stiff=1e-3 where=near
ha	python one.py out.jsonl disc:5:0.6 r0 r1 r2 r3 r4 r5
hb	python one.py out.jsonl disc:0.1:0.6 r0 r1 r2 r3 r4 r5
cq	python one.py out.jsonl disc:0.03 r0 r1 tol=1e-6 ng=14
