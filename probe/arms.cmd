d1	python -B mot.py out.jsonl scale=4 dt=.05
d2	python -B mot.py out.jsonl scale=4 dt=.025
d3	python -B mot.py out.jsonl scale=4 dt=.0125
d4	python -B mot.py out.jsonl scale=4 dt=.00625
d5	python -B mot.py out.jsonl scale=4 dt=.003125 steps=192
d6	python -B mot.py out.jsonl scale=4 dt=.0015625 steps=192
s8	python -B mot.py out.jsonl scale=8 dt=.05
s2	python -B mot.py out.jsonl scale=2 dt=.05
s1	python -B mot.py out.jsonl scale=1 dt=.05
h2	python -B mot.py out.jsonl scale=4 dt=.05 h=.5
z4	python -B mot.py out.jsonl scale=4 dt=.05 rho=1e-6
p3	python -B mot.py out.jsonl scale=4 dt=.0125 pc=2
p5	python -B mot.py out.jsonl scale=4 dt=.003125 pc=2 steps=192
b1	python -B mot.py out.jsonl scale=4 dt=.05 blind=1
b3	python -B mot.py out.jsonl scale=4 dt=.0125 blind=1
r3	python -B mot.py out.jsonl scale=4 dt=.0125 rho=10
r4	python -B mot.py out.jsonl scale=4 dt=.00625 rho=10
n12	python -B mot.py out.jsonl scale=4 dt=.05 n=12
n24	python -B mot.py out.jsonl scale=4 dt=.05 n=24
e8	python -B mot.py out.jsonl scale=8 dt=.003125
