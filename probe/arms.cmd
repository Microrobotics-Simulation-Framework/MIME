a	python -B mv.py out/a.json case=press rule=on w=1 off=.005 dt=.001 g=.015 V=.5 n=4
b	python -B mv.py out/b.json case=press rule=off w=-1 off=-.002 dt=.001 g=.015 V=.5 n=4
c	python -B mv.py out/c.json case=slide rule=on w=0 off=.37 dt=.001 n=4
d	python -B mv.py out/d.json case=press rule=on w=0 off=.37 dt=.001 g=.015 V=.5 n=4 direct=1
