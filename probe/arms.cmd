p0	python -B run.py out/p0.jsonl pair 0 16
p1	python -B run.py out/p1.jsonl pair 1 16
p2	python -B run.py out/p2.jsonl pair 2 16
p3	python -B run.py out/p3.jsonl pair 3 16
p4	python -B run.py out/p4.jsonl pair 4 16
p5	python -B run.py out/p5.jsonl pair 5 16
p6	python -B run.py out/p6.jsonl pair 6 16
p7	python -B run.py out/p7.jsonl pair 7 16
p8	python -B run.py out/p8.jsonl pair 8 16
p9	python -B run.py out/p9.jsonl pair 9 16
p10	python -B run.py out/p10.jsonl pair 10 16
p11	python -B run.py out/p11.jsonl pair 11 16
p12	python -B run.py out/p12.jsonl pair 12 16
p13	python -B run.py out/p13.jsonl pair 13 16
p14	python -B run.py out/p14.jsonl pair 14 16
p15	python -B run.py out/p15.jsonl pair 15 16
m1	python -B mot.py out/m1.json case=close kind=pair g0=1.01 V=.5 dt=.025 n=40
m2	python -B mot.py out/m2.json case=close kind=pair g0=1.01 V=.5 dt=.025 n=40 h=.5
n1	python -B mot.py out/n1.json case=close kind=pair g0=.101 V=.05 dt=.025 n=40
n2	python -B mot.py out/n2.json case=close kind=pair g0=.101 V=.05 dt=.025 n=40 h=.5
