o1	python rows.py out.jsonl disc:0.1 1e-4@0.01 1e-2@0.1 1e-3@0.1
t4	python rows.py out.jsonl disc:0.1 0.3@0 0.01@0 3e-4@0 r0 1e-6@0 tau=4 modes=E,T
t8	python rows.py out.jsonl disc:0.1 0.3@0 0.01@0 3e-4@0 r0 1e-6@0 tau=8 modes=E,T
h4	python rows.py out.jsonl disc:0.1 0.3@0 0.01@0 3e-4@0 r0 1e-6@0 Hc=4 modes=E,none
h10	python rows.py out.jsonl disc:0.1 0.3@0 0.01@0 3e-4@0 r0 1e-6@0 Hc=10 modes=E,none
q0	python rows.py out.jsonl disc:0.1 r0 0.01@0 3e-4@0 1e-8@0 modes=E,plant
q1	python rows.py out.jsonl disc:0.1 0.01@0 1e-6@0 y1=1 modes=E,plant
x0	python rows.py out.jsonl disc:0.1 1e-9@0 1e-11@0 1e-12@0 y1=1 modes=E,T
x1	python rows.py out.jsonl disc:0.1 1e-13@0 1e-14@0 y1=1 modes=E,none
x2	python rows.py out.jsonl disc:0.1 1e-11@0 1e-12@0 1e-13@0 1e-14@0 modes=E
x3	python rows.py out.jsonl disc:0.1 1e-12@0 1e-13@0 y1=1 modes=E fac=0
w0	python rows.py out.jsonl disc:0.1 r1 0.01@0 3e-4@0 1e-6@0 modes=E
w1	python rows.py out.jsonl disc:0.1 1e-3@0.01 0.01@0.01 modes=E
w2	python rows.py out.jsonl notch:0.1 r0 r1 modes=E
