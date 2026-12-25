c1	python rows.py out.jsonl disc:0.1 0.3@0 3e-4@0 1e-8@0 lay=conf modes=E,none
c2	python rows.py out.jsonl disc:0.1 0.3@0 3e-4@0 1e-8@0 1e-12@0 lay=conf y1=1 modes=E
c3	python rows.py out.jsonl disc:0.1 1e-3@0.01 1e-12@0 r1 lay=conf modes=E,T
c4	python rows.py out.jsonl notch:0.1 r0 r1 lay=conf modes=E
c5	python rows.py out.jsonl disc:0.001 r0 r3 lay=conf modes=E
c6	python rows.py out.jsonl disc:0.1 r0 3e-4@0 L=3 lay=conf modes=E
c7	python rows.py out.jsonl box3:1 none Hc=3 lay=conf modes=E,none
c8	python rows.py out.jsonl box3:1 1.0001,-1.5,-1.5,2.2,1.5,1.5 Hc=3 lay=conf modes=E
c9	python rows.py out.jsonl disc:0.1 r0 3e-4@0 lay=conf tau=4 modes=E
