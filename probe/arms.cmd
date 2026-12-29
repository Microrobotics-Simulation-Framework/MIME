se0	python -W ignore att.py out.jsonl q=1.6/1.2 edge:1e-4:100:1e3:0.1 edge:1e-4:100:1e3:0.095 edge:1e-4:100:1e3:0.09 edge:1e-4:100:1e3:0.085 edge:1e-4:100:1e3:0.08 edge:1e-4:100:1e3:0.075 edge:1e-4:100:1e3:0.07 edge:1e-4:100:1e3:0.065 edge:1e-4:100:1e3:0.06 edge:1e-4:100:1e3:0.055 edge:1e-4:100:1e3:0.05 edge:1e-4:100:1e3:0.045 edge:1e-4:100:1e3:0.04 edge:1e-4:100:1e3:0.035 edge:1e-4:100:1e3:0.03
se1	python -W ignore att.py out.jsonl q=1.6/1.2 edge:1e-4:100:1e3:0.03 edge:1e-4:100:1e3:0.025 edge:1e-4:100:1e3:0.02 edge:1e-4:100:1e3:0.015 edge:1e-4:100:1e3:0.01 edge:1e-4:100:1e3:0.005 edge:1e-4:100:1e3:0 edge:1e-4:100:1e3:-0.005 edge:1e-4:100:1e3:-0.01 edge:1e-4:100:1e3:-0.015 edge:1e-4:100:1e3:-0.02 edge:1e-4:100:1e3:-0.025 edge:1e-4:100:1e3:-0.03 edge:1e-4:100:1e3:-0.035 edge:1e-4:100:1e3:-0.04
se2	python -W ignore att.py out.jsonl q=1.6/1.2 edge:1e-4:100:1e3:-0.04 edge:1e-4:100:1e3:-0.045 edge:1e-4:100:1e3:-0.05 edge:1e-4:100:1e3:-0.055 edge:1e-4:100:1e3:-0.06 edge:1e-4:100:1e3:-0.065 edge:1e-4:100:1e3:-0.07 edge:1e-4:100:1e3:-0.075 edge:1e-4:100:1e3:-0.08 edge:1e-4:100:1e3:-0.085 edge:1e-4:100:1e3:-0.09 edge:1e-4:100:1e3:-0.095 edge:1e-4:100:1e3:-0.1
ed	python -W ignore att.py out.jsonl q=1.6/1.1 edge:0.096:99.7:778:-0.02 edge:0.000851:1.03e+03:332:-0.087 edge:8.55e-06:1e+06:6.92e+03:0.0425 edge:1e-6:100:100:.8 edge:1e-6:100:1e4:.8 edge:1e-5:1e4:100:.8
cp	python -W ignore att.py out.jsonl q=1.6/1.1,qp=.6,nl=3,ng=7 rr:1e-5:100:1e4:0 rr:1e-6:100:1e4:0
cd	python -W ignore att.py out.jsonl q=1.6/1.1,delta=1e-14 rr:1e-5:100:1e4:0 rr:1e-6:100:1e4:0
ch	python -W ignore att.py out.jsonl q=1.6/1.1,f=.5,qp=.8 rr:1e-5:100:1e4:0 rr:1e-6:100:1e4:0
cq	python -W ignore att.py out.jsonl q=1.6/1.1,ng=10 rr:1e-5:100:1e4:0 rr:1e-6:100:1e4:0
jp	FINE=1 python -W ignore jud2.py out.jsonl 1 disc:1e-6:100 discb:1e-5:100:1e4
jh	FINE=1 python -W ignore jud2.py out.jsonl .5 disc:1e-6:100
jr	FINE=1 python -W ignore jud2.py out.jsonl 1 post:.0005:1.46e4 disc:1e-4:1e6
