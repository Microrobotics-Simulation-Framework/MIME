r6d_a	python -W ignore dense.py path o.jsonl case=bt N=128 steps=64 h=.25 p=2 fac=long
r6d_b	python -W ignore dense.py path o.jsonl case=bt N=128 steps=64 h=.25 p=2 fac=long frame=1
r6d_c	python -W ignore dense.py path o.jsonl case=bt N=64 steps=40 h=.25 p=2 fac=long frame=1
r6d_d	python -W ignore dense.py path o.jsonl case=bt N=64 steps=40 h=.25 p=3 fac=long
r6d_e	python -W ignore dense.py path o.jsonl case=bt N=32 h=.5 p=2 fac=long frame=1
