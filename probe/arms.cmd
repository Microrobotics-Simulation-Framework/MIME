dn8	python go.py o.jsonl flat:0.01 gam=0 L=10 q=1 m=8 ng=8 reg=throat tag=dn .37:.3:0
dn12	python go.py o.jsonl flat:0.01 gam=0 L=10 q=1 m=8 ng=12 reg=throat tag=dn .37:.3:0
dn14	python go.py o.jsonl flat:0.01 gam=0 L=10 q=1 m=8 ng=14 reg=throat tag=dn .37:.3:0
d9	python go.py o.jsonl flat:0.01 gam=0 L=9 q=1 m=8 ng=16 reg=throat tag=d9 .37:.3:0
dg1	python go.py o.jsonl flat:0.1 gam=0 L=10 q=1 m=8 reg=throat tag=dg1 .37:.3:0 && python go.py o.jsonl flat:0.1 gam=0 L=10 q=1 m=8 wl=0 reg=throat tag=dg1h .37:.3:0
dg3	python go.py o.jsonl flat:0.03 gam=0 L=8 q=1 m=8 reg=throat tag=dg3 .37:.3:0 && python go.py o.jsonl flat:0.03 gam=0 L=8 q=1 m=8 wl=0 reg=throat tag=dg3h .37:.3:0 && python go.py o.jsonl flat:0.03 gam=0 L=9 q=1 m=8 reg=throat tag=dg3 .37:.3:0 && python go.py o.jsonl flat:0.03 gam=0 L=9 q=1 m=8 wl=0 reg=throat tag=dg3h .37:.3:0
dg4	python go.py o.jsonl flat:0.001 gam=0 L=13 q=1 m=8 reg=throat tag=dg4 .37:.3:0
dg4h	python go.py o.jsonl flat:0.001 gam=0 L=13 q=1 m=8 wl=0 reg=throat tag=dg4h .37:.3:0
