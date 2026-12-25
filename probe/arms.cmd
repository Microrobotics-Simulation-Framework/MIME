a	python cnt.py out.jsonl plain H=5 lam=0.25 arms=E,Ea,E0,1,2,G,T
b	python cnt.py out.jsonl sheet:1e-4 H=5 lam=0.25 arms=E,E0,G,T,1s,Gs
c	python cnt.py out.jsonl ball:0.1:1 H=5 lam=0.25 arms=E,Ea,E0,1,G,T,1s,Gs
d	python cnt.py out.jsonl ball:0.001:2 H=5 lam=0.25 arms=E,Ea,E0,1,G,T,1s,Gs
e	python cnt.py out.jsonl ball:1:3 H=5 dep=2 arms=E,E0
