g1	python go.py o.jsonl flat:0.01 gam=1e-4,1e-2,1 L=6 q=1 m=8 reg=throat tag=flat .37:.3:0 0.005@0 0.005@.002
g5	python go.py o.jsonl flat:0.01 gam=1e-4,1e-2,1 L=6 q=.5 m=16 reg=throat tag=flat .37:.3:0 0.005@0 0.005@.002
g25	python go.py o.jsonl flat:0.01 gam=1e-4,1e-2,1 L=6 q=.25 m=32 reg=throat tag=flat .37:.3:0 0.005@0 0.005@.002
h1	python go.py o.jsonl flat:0.001 gam=1e-4,1e-2,1 L=6 q=1 m=8 reg=throat tag=flat .37:.3:0 0.0005@0 0.0005@.002
h5	python go.py o.jsonl flat:0.001 gam=1e-4,1e-2,1 L=6 q=.5 m=16 reg=throat tag=flat .37:.3:0 0.0005@0 0.0005@.002
h25	python go.py o.jsonl flat:0.001 gam=1e-4,1e-2,1 L=6 q=.25 m=32 reg=throat tag=flat .37:.3:0 0.0005@0 0.0005@.002
k1	python go.py o.jsonl flat:0.01 gam=1e-2 L=4 q=1 m=8 reg=throat tag=flatK .37:.3:0
k2	python go.py o.jsonl flat:0.01 gam=1e-2 L=5 q=1 m=8 reg=throat tag=flatK .37:.3:0
k3	python go.py o.jsonl flat:0.01 gam=1e-2 L=6 q=1 m=8 reg=throat tag=flatK .37:.3:0
k4	python go.py o.jsonl flat:0.01 gam=1e-2 L=8 q=1 m=8 reg=throat tag=flatK .37:.3:0
