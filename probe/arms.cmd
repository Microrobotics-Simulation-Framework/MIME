x1	python -B -W ignore can.py n=6 m=3 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 sig=.033 rsz=.08 tau="(1e-10,)" mot=x gap=.1 > out/x1.txt
x3	python -B -W ignore can.py n=6 m=3 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 sig=.033 rsz=.08 tau="(1e-10,)" mot=x gap=.03 > out/x3.txt
z	python -B -W ignore can.py n=6 m=3 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 sig=.033 rsz=.08 tau="(1e-10,)" mot=z -- gap=.1 -- gap=.03 > out/z.txt
t4	python -B -W ignore can.py n=4 m=2 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 tau="(1e-10,)" gap=.1 -- mot=z tilt=.7854 -- mot=x tilt=.7854 -- mot=z tilt=1.5708 -- mot=x tilt=1.5708 > out/t4.txt
t6	python -B -W ignore can.py n=6 m=3 nl=2 hR=.5 cyl="(1.,1.)" na=12 nr=6 nm=5 sig=.033 rsz=.08 tau="(1e-10,)" gap=.1 -- mot=z tilt=.7854 -- mot=z tilt=1.5708 > out/t6.txt
