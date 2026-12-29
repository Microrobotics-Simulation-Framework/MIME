F1	python -W ignore slow.py out.jsonl case=floor who=form half=1
F2	python -W ignore slow.py out.jsonl case=floor who=form half=2
R1	python -W ignore slow.py out.jsonl case=floor who=ref half=1
R2	python -W ignore slow.py out.jsonl case=floor who=ref half=2
P0	python -W ignore slow.py out.jsonl case=pair who=form G=100/1000
P1	python -W ignore slow.py out.jsonl case=pair who=form G=100/1000 half=1
Q0	python -W ignore slow.py out.jsonl case=pair who=ref G=100/1000
Q1	python -W ignore slow.py out.jsonl case=pair who=ref G=100/1000 half=1
Fh	python -W ignore slow.py out.jsonl case=floor who=form f=.5
Fs	python -W ignore slow.py out.jsonl case=floor who=form hot=6
Ps	python -W ignore slow.py out.jsonl case=pair who=form G=100/1000 hot=6
Rq	python -W ignore slow.py out.jsonl case=floor who=ref q=.6
Rk	python -W ignore slow.py out.jsonl case=floor who=ref k=3
N0	python -W ignore slow.py out.jsonl case=floor who=form p0=1e-9 tau=0 T=3000 d0=.2 dm=300
N1	python -W ignore slow.py out.jsonl case=floor who=ref p0=1e-9 tau=0 T=3000 d0=.2 dm=300
S0	python -W ignore slow.py out.jsonl case=floor who=form s=.001 T=3000/6000/9000/9030 dm=600/600/600/2
S1	python -W ignore slow.py out.jsonl case=floor who=ref s=.001 T=3000/6000/9000/9030 dm=600/600/600/2
