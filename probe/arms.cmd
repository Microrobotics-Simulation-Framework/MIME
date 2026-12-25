f1	python rows.py out.jsonl disc:0.1 1e-12@0 1e-3@0.01 modes=E,none && python rows.py out.jsonl notch:0.1 r0 modes=E,none
f2	python rows.py out.jsonl disc:0.1 r0 3e-4@0 lay=conf modes=E,none && python rows.py out.jsonl disc:0.1 1e-8@0 y1=1 lay=conf modes=E
f3	python rows.py out.jsonl disc:0.1 1e-12@0 1e-3@0.01 lay=conf modes=E && python rows.py out.jsonl notch:0.1 r0 lay=conf modes=E,none
f4	python rows.py out.jsonl disc:0.1 r0 L=3 modes=E,none && python rows.py out.jsonl disc:0.1 r0 L=3 lay=conf modes=E
f5	python rows.py out.jsonl box3:1 1.0001,-1.5,-1.5,2.2,1.5,1.5 Hc=3 modes=E,none && python rows.py out.jsonl box3:1 1.0001,-1.5,-1.5,2.2,1.5,1.5 Hc=3 lay=conf modes=E
