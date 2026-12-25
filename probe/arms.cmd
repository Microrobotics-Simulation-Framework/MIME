s00	python sel.py out.jsonl disc:0.1 0.3@0 d=0.5
s01	python sel.py out.jsonl disc:0.1 0.1@0 d=0.5
s02	python sel.py out.jsonl disc:0.1 0.03@0 d=0.5
s03	python sel.py out.jsonl disc:0.1 0.01@0 d=0.5
s04	python sel.py out.jsonl disc:0.1 3e-3@0 d=0.5
s05	python sel.py out.jsonl disc:0.1 1e-3@0 d=0.5
s06	python sel.py out.jsonl disc:0.1 3e-4@0 d=0.5
s07	python sel.py out.jsonl disc:0.1 1e-4@0 d=0.5
s08	python sel.py out.jsonl disc:0.1 1e-6@0 d=0.5
s09	python sel.py out.jsonl disc:0.1 1e-8@0 d=0.5
r0	python sel.py out.jsonl disc:0.1 r0 r1 d=0.5
f0	python sel.py out.jsonl disc:0.001 r0 r3 d=0.5
g0	python sel.py out.jsonl disc:0.03 3e-3@0 3e-4@0 d=0.5
s10	python sel.py out.jsonl disc:0.1 0.3@0 d=1.5
s11	python sel.py out.jsonl disc:0.1 0.1@0 d=1.5
s12	python sel.py out.jsonl disc:0.1 0.03@0 d=1.5
s13	python sel.py out.jsonl disc:0.1 0.01@0 d=1.5
s14	python sel.py out.jsonl disc:0.1 3e-3@0 d=1.5
s15	python sel.py out.jsonl disc:0.1 1e-3@0 d=1.5
s16	python sel.py out.jsonl disc:0.1 3e-4@0 d=1.5
s17	python sel.py out.jsonl disc:0.1 1e-4@0 d=1.5
s18	python sel.py out.jsonl disc:0.1 1e-6@0 d=1.5
s19	python sel.py out.jsonl disc:0.1 1e-8@0 d=1.5
r1	python sel.py out.jsonl disc:0.1 r0 r1 d=1.5
f1	python sel.py out.jsonl disc:0.001 r0 r3 d=1.5
g1	python sel.py out.jsonl disc:0.03 3e-3@0 3e-4@0 d=1.5
t4a	python sel.py out.jsonl disc:0.1 0.3@0 0.01@0 3e-4@0 d=0.5 tau=4 modes=tau
t4b	python sel.py out.jsonl disc:0.1 r0 1e-6@0 d=0.5 tau=4 modes=tau
t8a	python sel.py out.jsonl disc:0.1 0.3@0 0.01@0 3e-4@0 d=0.5 tau=8 modes=tau
t8b	python sel.py out.jsonl disc:0.1 r0 1e-6@0 d=0.5 tau=8 modes=tau
h4a	python sel.py out.jsonl disc:0.1 0.3@0 0.01@0 3e-4@0 d=0.5 Hc=4 modes=tau,none
h4b	python sel.py out.jsonl disc:0.1 r0 1e-6@0 d=0.5 Hc=4 modes=tau,none
h10a	python sel.py out.jsonl disc:0.1 0.3@0 0.01@0 3e-4@0 d=0.5 Hc=10 modes=tau,none
h10b	python sel.py out.jsonl disc:0.1 r0 1e-6@0 d=0.5 Hc=10 modes=tau,none
