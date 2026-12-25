s00	python rows.py out.jsonl disc:0.1 0.3@0 0.1@0 0.03@0 0.01@0
s01	python rows.py out.jsonl disc:0.1 3e-3@0 1e-3@0 3e-4@0 1e-4@0
s02	python rows.py out.jsonl disc:0.1 1e-6@0 1e-8@0 1e-10@0 1e-12@0
s10	python rows.py out.jsonl disc:0.1 0.3@0 0.1@0 0.03@0 0.01@0 y1=1
s11	python rows.py out.jsonl disc:0.1 3e-3@0 1e-3@0 3e-4@0 1e-4@0 y1=1
s12	python rows.py out.jsonl disc:0.1 1e-6@0 1e-8@0 1e-10@0 1e-12@0 y1=1
r0	python rows.py out.jsonl disc:0.1 r1 r20 r21 r22
f0	python rows.py out.jsonl disc:0.001 r0 r3
c0	python rows.py out.jsonl disc:0.01 T18,0,0.3,2.5 T18,0,1e-6,2.5 T18,0,1e-12,2.5
n0	python rows.py out.jsonl notch:0.1 r0 r1
o0	python rows.py out.jsonl disc:0.1 0.01@0.01 1e-3@0.001 1e-3@0.01
