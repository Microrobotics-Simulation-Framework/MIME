s	python -B -W ignore can.py n=4 m=2 nl=2 hR=.5 cyl="(1.,1.)" nm=5 tau="(1e-10,)" cond=0 gap=.03 na=12 nr=8 rsz=.05 sig=.01 -- mot=x -- mot=z > out/s.txt
a	python -B -W ignore can.py n=4 m=2 nl=2 hR=.5 cyl="(1.,1.)" nm=5 tau="(1e-10,)" cond=0 gap=.03 na=20 nr=6 -- mot=x -- mot=z > out/a.txt
n	python -B -W ignore can.py n=4 m=2 nl=2 hR=.5 cyl="(1.,1.)" nm=5 tau="(1e-10,)" cond=0 gap=.03 na=12 nr=9 -- mot=x -- mot=z > out/n.txt
