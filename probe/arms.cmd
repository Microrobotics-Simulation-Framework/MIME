c1	python gap.py out/a.json n=1 laws=quad,share && python gap.py out/b.json n=1 bal=0 laws=quad,share
c2	python gap.py out/a.json n=2 && python gap.py out/b.json n=2 bal=0 laws=quad,share && python gap.py out/c.json n=2 laws=mix,share trace=1e-6
c4	python gap.py out/a.json n=4 laws=quad,share && python gap.py out/b.json n=4 bal=1 laws=quad,share
c2f	python gap.py out/a.json n=2 hc=.125 laws=quad,share && python gap.py out/b.json n=2 bal=0 hc=.125 laws=quad,share
c2g	python gap.py out/a.json n=2 hc=.0625 laws=quad,share
c2q	python gap.py out/a.json n=2 nq=10 laws=quad,share
c2t	python gap.py out/a.json n=2 laws=quad tol=1e-3; python gap.py out/b.json n=2 laws=quad tol=1e-5; python gap.py out/c.json n=2 laws=quad tol=1e-6; true
g4	python gap.py out/a.json n=4 g1=.002 laws=quad,share
t2	python gap.py out/a.json scene=tilt n=2 laws=quad,share && python gap.py out/b.json scene=tilt n=1 laws=quad,share
p4	python gap.py out/a.json scene=pass n=4 laws=quad,share && python gap.py out/b.json scene=pass n=4 map=M laws=quad,share
p8	python gap.py out/a.json scene=pass n=8 hc=.125 laws=quad,share
s	for m in 1 2 4 8 16 32; do python gap.py out/s$m.json n=2 map=S laws=quad start=smooth bal=0 sub=$m; done
