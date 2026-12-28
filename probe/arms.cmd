g	python gap.py out/c1.json n=1 && python gap.py out/c4.json n=4 laws=quad,share && python gap.py out/g4.json n=4 g1=.002 laws=quad,share && python gap.py out/q.json n=2 nq=10 laws=quad,share
p	python gap.py out/p4.json scene=pass n=4 laws=quad,share && python gap.py out/p8.json scene=pass n=8 hc=.125 laws=quad,share && python gap.py out/t1.json scene=tilt n=1 laws=quad,share && python gap.py out/t4.json scene=tilt n=4 hc=.125 laws=quad,share
h1	python heatrun.py out/both.json case=both n=3
h2	python heatrun.py out/plain.json case=plain n=3
h3	python heatrun.py out/plain0.json case=plain n=3 mod=march0
h4	python heatrun.py out/hurt.json case=hurt n=2 && python heatrun.py out/hurt0.json case=hurt n=2 mod=march0
h5	python heatrun.py out/rigid.json case=rigid n=4 && python heatrun.py out/nan.json case=nan n=1
