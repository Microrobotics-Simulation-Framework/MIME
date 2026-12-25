p1	python -B mot.py out/p1.json case=press h=1
p2	python -B mot.py out/p2.json case=press h=.5
p4	python -B mot.py out/p4.json case=press h=.25
pt	python -B mot.py out/pt.json case=press h=1 dt=.025 n=80
q1	python -B mot.py out/q1.json case=press h=1 g0=.5005 V=.1 n=100
q2	python -B mot.py out/q2.json case=press h=.5 g0=.5005 V=.1 n=100
fa	python -B mot.py out/fa.json case=fall h=1 n=150 only=a
fd	python -B mot.py out/fd.json case=fall h=1 n=150 only=d
fe	python -B mot.py out/fe.json case=fall h=.5 n=150 only=d
s1	python -B mot.py out/s1.json case=slide h=1 g0=.01 n=60
s2	python -B mot.py out/s2.json case=slide h=.5 g0=.01 n=60
