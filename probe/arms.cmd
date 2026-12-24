k4	python go.py o.jsonl flat:0.01 gam=1e-2 L=4 q=1 m=8 wl=0 reg=throat tag=flatK0 .37:.3:0
k5	python go.py o.jsonl flat:0.01 gam=1e-2 L=5 q=1 m=8 wl=0 reg=throat tag=flatK0 .37:.3:0
k6	python go.py o.jsonl flat:0.01 gam=1e-2 L=6 q=1 m=8 wl=0 reg=throat tag=flatK0 .37:.3:0
k8	python go.py o.jsonl flat:0.01 gam=1e-2 L=8 q=1 m=8 wl=0 reg=throat tag=flatK0 .37:.3:0
k9	python go.py o.jsonl flat:0.01 gam=1e-2 L=10 q=1 m=8 reg=throat tag=flatK .37:.3:0
g5	python go.py o.jsonl flat:0.01 gam=1e-2 L=6 q=.5 m=16 wl=0 reg=throat tag=flat0 .37:.3:0
g25	python go.py o.jsonl flat:0.01 gam=1e-2 L=6 q=.25 m=32 wl=0 reg=throat tag=flat0 .37:.3:0
d8	python go.py o.jsonl disc:0.01 gam=1e-2 L=8 q=1 tag=dK r0 r1
d5	python go.py o.jsonl disc:0.01 gam=1e-2 L=5 q=1 tag=dK r0 r1
d1	python go.py o.jsonl disc:0.01 gam=1e-2 L=6 q=1 wl=0 tag=dK0 r0 r1 r2 r3 r4 r5
d5h	python go.py o.jsonl disc:0.01 gam=1e-2 L=6 q=.5 wl=0 tag=dK0 r0 r1 r2
d25h	python go.py o.jsonl disc:0.01 gam=1e-2 L=6 q=.25 wl=0 tag=dK0 r0 r1
