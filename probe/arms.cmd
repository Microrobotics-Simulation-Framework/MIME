a	python -B -W ignore can.py n=6 m=3 nl=4 pack=3. rings="(1.03,1.13,1.35)" hR=.5 cyl="(1.,1.)" na=12 nr=5 nm=5 sig=.03 rsz=.06 tau="(1e-10,)" cond=0 gap=.03 mot=x > out/a.txt
b	python -B -W ignore can.py n=6 m=3 nl=4 pack=3. rings="(1.03,1.13,1.35)" hR=.5 cyl="(1.,1.)" na=12 nr=5 nm=5 sig=.03 rsz=.06 tau="(1e-10,)" cond=0 gap=.03 mot=z > out/b.txt
c	python -B -W ignore can.py n=4 m=2 nl=4 pack=5. rings="(1.03,1.13,1.35)" hR=.5 cyl="(1.,1.)" na=12 nr=5 nm=5 sig=.03 rsz=.06 tau="(1e-10,)" gap=.03 -- mot=x -- mot=z > out/c.txt
d	python -B -W ignore can.py n=4 m=2 nl=4 pack=5. rings="(1.03,1.13,1.35)" hR=.5 cyl="(1.,1.)" na=12 nr=5 nm=5 sig=.03 rsz=.06 tau="(1e-10,)" gap=.1 -- mot=x -- mot=z > out/d.txt
