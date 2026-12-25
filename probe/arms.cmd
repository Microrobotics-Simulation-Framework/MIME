a	python cnt.py out.jsonl plain lam=0.25 arms=E,Ea,E0,1,1s,2s,3s,G,Gs,T && python cnt.py out.jsonl sheet:1e-1 lam=0.25 arms=E,Ea,E0,1,1s,2s,3s,G,Gs,T
b	python cnt.py out.jsonl sheet:1e-2 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T && python cnt.py out.jsonl sheet:1e-4 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T
c	python cnt.py out.jsonl sheet:1e-6 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T && python cnt.py out.jsonl sheet:1e-8 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T
d	python cnt.py out.jsonl sheett:1e-2 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T && python cnt.py out.jsonl sheett:1e-4 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T
e	python cnt.py out.jsonl sheett:1e-6 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T && python cnt.py out.jsonl sheett:1e-8 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T
f	python cnt.py out.jsonl body lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T && python cnt.py out.jsonl film:0.1 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T
g	python cnt.py out.jsonl film:0.01 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T && python cnt.py out.jsonl film:1e-4 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T
h	python cnt.py out.jsonl film2:0.1 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T && python cnt.py out.jsonl film2:0.001 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T
i	python cnt.py out.jsonl film2:1e-5 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T && python cnt.py out.jsonl throat:0.3 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T
j	python cnt.py out.jsonl throat:0.03 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T && python cnt.py out.jsonl throat:0.003 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T
k	python cnt.py out.jsonl throatt:0.03 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T && python cnt.py out.jsonl throatt:0.003 lam=0.25 arms=E,Ea,E0,1,1s,G,Gs,T
l	python cnt.py out.jsonl sheet:1e-6 dep=2 arms=E,E0 && python cnt.py out.jsonl sheett:1e-6 dep=2 arms=E,E0 && python cnt.py out.jsonl film2:0.001 dep=2 arms=E,E0 && python cnt.py out.jsonl throatt:0.003 dep=2 arms=E,E0
m	python cnt.py out.jsonl plain H=5 lam=0.25 arms=E,1s,G,T
n	python cnt.py out.jsonl sheet:1e-4 H=5 lam=0.25 arms=E,E0,1s,G,Gs,T
o	python cnt.py out.jsonl ball:0.1:1 H=5 lam=0.25 arms=E,E0,1s,G,Gs,T && python cnt.py out.jsonl ball:0.01:4 H=5 lam=0.25 arms=E,E0,1s,G,Gs,T
p	python cnt.py out.jsonl ball:0.001:2 H=5 lam=0.25 arms=E,E0,1s,G,Gs,T && python cnt.py out.jsonl ball:1:3 H=5 lam=0.25 arms=E,E0,1s,G,Gs,T
q	python cnt.py out.jsonl plain sheet:1e-4 tau=1.5 lam=0.4 arms=E,1s,2s,Gs
r	python cnt.py out.jsonl plain sheet:1e-4 tau=3 lam=0.25 arms=E,1s,Gs && python cnt.py out.jsonl sheet:1e-4 lam=0.5 arms=1s,2s
