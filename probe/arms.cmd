r6l_0a	python -W ignore bank.py o.jsonl kind=fins g=.01 h=1,.5,.35 forms=cut,long NL=1 rank=1
r6l_0m	python -W ignore dense.py path o.jsonl case=bt N=128 h=.5 steps=3 fac=lay
r6l_0b	python -W ignore dense.py acc o.jsonl key=level:1 a=1e4 h=.25 fac=lay lat=1
r6l_0z	python -W ignore zbank.py o.jsonl kind=pair g=.001 h=1 NL=1
