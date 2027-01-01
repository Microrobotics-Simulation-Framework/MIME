r	python -B -W ignore can.py n=4 m=2 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 tau="(1e-10,)" cond=0 gap=.03 rsz=.015 -- mot=x -- mot=z > out/r.txt
h	python -B -W ignore can.py n=4 m=2 nl=2 hR=.33 cyl="(1.,1.)" na=12 nr=6 nm=5 tau="(1e-10,)" cond=0 gap=.03 -- mot=x -- mot=z > out/h.txt
f	python -B -W ignore can.py n=4 m=2 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 tau="(1e-10,)" cond=0 gap=.03 l1=1.3 -- mot=x -- mot=z > out/f.txt
