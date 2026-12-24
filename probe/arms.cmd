b3	python go.py o.jsonl flat:0.01 gam=0 L=10 q=1 m=8 ng=16 tol=1e-6 reg=throat tag=b3 .37:.3:0
b3n	python go.py o.jsonl flat:0.01 gam=0 L=10 q=1 m=8 ng=16 reg=throat tag=b3n .37:.3:0
b3t	python go.py o.jsonl flat:0.01 gam=0 L=10 q=1 m=8 tol=1e-6 reg=throat tag=b3t .37:.3:0
b3h	python go.py o.jsonl flat:0.01 gam=0 L=10 q=1 m=8 ng=16 tol=1e-6 wl=0 reg=throat tag=b3h .37:.3:0
b4	python go.py o.jsonl flat:0.01 gam=0 L=9 q=1 m=8 reg=throat tag=b4 .37:.3:0 && python go.py o.jsonl flat:0.01 gam=0 L=7 q=1 m=8 reg=throat tag=b4 .37:.3:0 && python go.py o.jsonl flat:0.01 gam=0 L=9 q=1 m=8 wl=0 reg=throat tag=b4h .37:.3:0
bq	python go.py o.jsonl flat:0.01 gam=0 L=10 q=1 m=8 qr=1 reg=throat tag=bq .37:.3:0 && python go.py o.jsonl flat:0.01 gam=0 L=10 q=1 m=8 qr=1 wl=0 reg=throat tag=bqh .37:.3:0
bg1	python go.py o.jsonl flat:0.1 gam=0 L=7 q=1 m=8 reg=throat tag=bg1 .37:.3:0 && python go.py o.jsonl flat:0.1 gam=0 L=7 q=1 m=8 wl=0 reg=throat tag=bg1h .37:.3:0 && python go.py o.jsonl flat:0.1 gam=0 L=5 q=1 m=8 reg=throat tag=bg1 .37:.3:0 && python go.py o.jsonl flat:0.1 gam=0 L=5 q=1 m=8 wl=0 reg=throat tag=bg1h .37:.3:0
bg2	python go.py o.jsonl flat:0.001 gam=0 L=10 q=1 m=8 reg=throat tag=bg2 .37:.3:0 && python go.py o.jsonl flat:0.001 gam=0 L=10 q=1 m=8 wl=0 reg=throat tag=bg2h .37:.3:0
