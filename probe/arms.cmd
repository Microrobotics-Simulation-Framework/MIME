x1	python -B -W ignore can.py n=8 m=4 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 sig=.025 rsz=.08 tau="(1e-10,)" cond=0 mot=x gap=.1 > out/x1.txt
x3	python -B -W ignore can.py n=8 m=4 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 sig=.025 rsz=.08 tau="(1e-10,)" cond=0 mot=x gap=.03 > out/x3.txt
z1	python -B -W ignore can.py n=8 m=4 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 sig=.025 rsz=.08 tau="(1e-10,)" cond=0 mot=z gap=.1 > out/z1.txt
z3	python -B -W ignore can.py n=8 m=4 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 sig=.025 rsz=.08 tau="(1e-10,)" cond=0 mot=z gap=.03 > out/z3.txt
r1	python -B -W ignore can.py n=6 m=3 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 rim=0 rsz=.08 tau="(1e-10,)" cond=0 mot=x gap=.1 -- mot=x gap=.03 > out/r1.txt
