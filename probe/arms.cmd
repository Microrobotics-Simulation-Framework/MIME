a	python cnt.py out.jsonl plain sheet:1e-1 lam=0.25 arms=E,Ea,E0,1,2,3,G,T,1s,2s,Gs
b	python cnt.py out.jsonl sheet:1e-2 sheet:1e-4 lam=0.25 arms=E,Ea,E0,1,G,T,1s,2s,Gs
c	python cnt.py out.jsonl sheet:1e-6 sheet:1e-8 lam=0.25 arms=E,Ea,E0,1,G,T,1s,2s,Gs
d	python cnt.py out.jsonl sheett:1e-2 sheett:1e-6 lam=0.25 arms=E,Ea,E0,1,G,T,1s,2s,Gs
e	python cnt.py out.jsonl body film:0.1 lam=0.25 arms=E,Ea,E0,1,G,T,1s,2s,Gs
f	python cnt.py out.jsonl film:0.01 film:1e-4 lam=0.25 arms=E,Ea,E0,1,G,T,1s,2s,Gs
g	python cnt.py out.jsonl film2:0.1 film2:0.001 lam=0.25 arms=E,Ea,E0,1,G,T,1s,2s,Gs
h	python cnt.py out.jsonl throat:0.3 throat:0.03 throat:0.003 lam=0.25 arms=E,Ea,E0,1,G,T,1s,Gs
i	python cnt.py out.jsonl throatt:0.3 throatt:0.03 throatt:0.003 lam=0.25 arms=E,Ea,E0,1,G,T,1s,Gs
j	python cnt.py out.jsonl plain body sheet:1e-4 throatt:0.03 dep=2 arms=E,E0
k	python cnt.py out.jsonl plain tau=4 lam=0.25 arms=E,E0,1,1s && python cnt.py out.jsonl sheet:1e-4 tau=4 arms=E
