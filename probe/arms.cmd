h	python -B -W ignore can.py n=4 m=2 nl=2 hR=.35 cyl="(1.,1.)" na=12 nr=6 nm=5 tau="(1e-10,)" gap=.1 -- mot=x -- mot=z > out/h.txt
l	python -B -W ignore can.py n=4 m=2 nl=3 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 tau="(1e-10,)" gap=.1 -- mot=x -- mot=z > out/l.txt
p	python -B -W ignore can.py n=4 m=2 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 pack=1.7 tau="(1e-10,)" gap=.1 -- mot=x -- mot=z > out/p.txt
p6	python -B -W ignore can.py n=6 m=3 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 sig=.033 rsz=.08 pack=1.7 tau="(1e-10,)" gap=.1 -- mot=x -- mot=z > out/p6.txt
