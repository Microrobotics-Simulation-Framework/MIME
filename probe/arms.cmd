q4	python -B mot.py out/q4.json case=osc g0=1.01 T=2 dt=.5 n=4
q16	python -B mot.py out/q16.json case=osc g0=1.01 T=2 dt=.125 n=16
q64	python -B mot.py out/q64.json case=osc g0=1.01 T=2 dt=.03125 n=64
q128m	python -B mot.py out/q128m.json case=osc g0=1.01 T=2 dt=.015625 n=128 only=m
q256m	python -B mot.py out/q256m.json case=osc g0=1.01 T=2 dt=.0078125 n=256 only=m
q256h	python -B mot.py out/q256h.json case=osc g0=1.01 T=2 dt=.0078125 n=256 only=h
qh32	python -B mot.py out/qh32.json case=osc g0=1.01 T=2 dt=.0625 n=32 h=.5
q32	python -B mot.py out/q32.json case=osc g0=1.01 T=2 dt=.0625 n=32
n1	python -B mot.py out/n1.json case=close kind=pair g0=.101 V=.05 dt=.025 n=40
n2	python -B mot.py out/n2.json case=close kind=pair g0=.101 V=.05 dt=.025 n=40 h=.5
fm	python -B mot.py out/fm.json case=fall g0=2 dt=.05 n=100 only=m
fh	python -B mot.py out/fh.json case=fall g0=2 dt=.05 n=100 only=h
v1	python -B mot.py out/v1.json case=slide g0=.01 dt=.05 n=60
v2	python -B mot.py out/v2.json case=slide g0=.01 dt=.05 n=60 h=.5
