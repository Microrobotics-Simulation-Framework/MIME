fl1	python go.py o.jsonl flat:0.01 gam=1e-4,1e-2,1 L=6 q=1 reg=throat tag=flat .37:.3:0 .37:.45:0 0.005@0 0.005@.002
fl5	python go.py o.jsonl flat:0.01 gam=1e-4,1e-2,1 L=6 q=.5 reg=throat tag=flat .37:.3:0 .37:.45:0 0.005@0 0.005@.002
fl25	python go.py o.jsonl flat:0.01 gam=1e-4,1e-2,1 L=5 q=.25 reg=throat tag=flat .37:.3:0 .37:.45:0 0.005@0 0.005@.002
fm1	python go.py o.jsonl flat:0.001 gam=1e-4,1e-2,1 L=7 q=1 reg=throat tag=flat .37:.3:0 .37:.45:0 0.0005@0 0.0005@.002
fm5	python go.py o.jsonl flat:0.001 gam=1e-4,1e-2,1 L=7 q=.5 reg=throat tag=flat .37:.3:0 .37:.45:0 0.0005@0 0.0005@.002
fm25	python go.py o.jsonl flat:0.001 gam=1e-4,1e-2,1 L=6 q=.25 reg=throat tag=flat .37:.3:0 .37:.45:0 0.0005@0 0.0005@.002
xl1	python go.py o.jsonl disc:0.01 gam=1e-2 xl=0 q=1 tag=nox r0 r1 r2 r3 r4 r5
xl5	python go.py o.jsonl disc:0.01 gam=1e-2 xl=0 q=.5 tag=nox r0 r1 r2
