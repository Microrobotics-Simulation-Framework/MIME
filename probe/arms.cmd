q4	python -B mot.py out/q4.json case=osc g0=1.01 T=2 dt=.5 n=4
q8	python -B mot.py out/q8.json case=osc g0=1.01 T=2 dt=.25 n=8
q16	python -B mot.py out/q16.json case=osc g0=1.01 T=2 dt=.125 n=16
q32	python -B mot.py out/q32.json case=osc g0=1.01 T=2 dt=.0625 n=32
q64	python -B mot.py out/q64.json case=osc g0=1.01 T=2 dt=.03125 n=64
q128	python -B mot.py out/q128.json case=osc g0=1.01 T=2 dt=.015625 n=128
q256	python -B mot.py out/q256.json case=osc g0=1.01 T=2 dt=.0078125 n=256 only=r
qh32	python -B mot.py out/qh32.json case=osc g0=1.01 T=2 dt=.0625 n=32 h=.5
n1	python -B mot.py out/n1.json case=close kind=pair g0=.101 V=.05 dt=.025 n=40
n2	python -B mot.py out/n2.json case=close kind=pair g0=.101 V=.05 dt=.025 n=40 h=.5
f1	python -B mot.py out/f1.json case=fall g0=2 dt=.05 n=100 only=r
f2	python -B mot.py out/f2.json case=fall g0=2 dt=.05 n=60 only=r h=.5
v1	python -B mot.py out/v1.json case=slide g0=.01 dt=.05 n=60
v2	python -B mot.py out/v2.json case=slide g0=.01 dt=.05 n=60 h=.5
c0	python -B form.py out/c0.jsonl k1 0 16
c1	python -B form.py out/c1.jsonl k1 1 16
c2	python -B form.py out/c2.jsonl k1 2 16
c3	python -B form.py out/c3.jsonl k1 3 16
c4	python -B form.py out/c4.jsonl k1 4 16
c5	python -B form.py out/c5.jsonl k1 5 16
c6	python -B form.py out/c6.jsonl k1 6 16
c7	python -B form.py out/c7.jsonl k1 7 16
c8	python -B form.py out/c8.jsonl k1 8 16
c9	python -B form.py out/c9.jsonl k1 9 16
c10	python -B form.py out/c10.jsonl k1 10 16
c11	python -B form.py out/c11.jsonl k1 11 16
c12	python -B form.py out/c12.jsonl k1 12 16
c13	python -B form.py out/c13.jsonl k1 13 16
c14	python -B form.py out/c14.jsonl k1 14 16
c15	python -B form.py out/c15.jsonl k1 15 16
e0	python -B form.py out/e0.jsonl k2 0 1
