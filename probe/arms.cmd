a0	python sel.py out.jsonl disc:0.1 0.3@0 3e-4@0 d=0.5 modes=tau,plant ko=1
a1	python sel.py out.jsonl disc:0.1 1e-6@0 1e-8@0 d=0.5 modes=tau,plant ko=1
a2	python sel.py out.jsonl disc:0.1 1e-10@0 1e-11@0 d=0.5 modes=tau,plant ko=1
a3	python sel.py out.jsonl disc:0.1 1e-12@0 d=0.5 modes=tau,plant,none ko=1
a4	python sel.py out.jsonl disc:0.1 1e-6@0 1e-10@0 d=0.5 y1=1 modes=tau,plant
o1	python sel.py out.jsonl disc:0.1 1e-3@0.01 1e-4@0.01 d=0.5 modes=tau,plant,none ko=1
o2	python sel.py out.jsonl disc:0.1 1e-2@0.1 1e-3@0.1 d=0.5 modes=tau,plant ko=1
n2	python sel.py out.jsonl notch:0.1 r0 r1 d=0.5 modes=tau,plant ko=1
r4	python sel.py out.jsonl disc:0.1 r0 r1 d=0.5 modes=tau,plant ko=1
f2	python sel.py out.jsonl disc:0.001 r0 r3 d=0.5 modes=tau,plant ko=1
t5	python sel.py out.jsonl disc:0.1 3e-4@0 r0 d=0.5 tau=4 modes=tau,plant
t6	python sel.py out.jsonl disc:0.1 3e-4@0 r0 d=1.5 modes=tau,plant
