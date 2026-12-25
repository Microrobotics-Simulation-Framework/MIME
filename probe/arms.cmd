joint2a	python cases.py joint T=4 h=.2,.1,.05 / ratio=1 sch=C / ratio=100 sch=C / ratio=1e4 sch=C / ratio=1e6 sch=C
joint2b	python cases.py joint T=4 h=.2,.1,.05 / ratio=1 / ratio=100 / ratio=1e4 / ratio=1e6
jointctl	python cases.py joint T=4 h=.2,.1,.05 sch=C frame=0 / ratio=1 / ratio=100 / ratio=1e4 / ratio=1e6
joint3a	python cases.py joint dim=3 nx=1 ny=1 T=2 h=.2,.1,.05 / ratio=1 / ratio=1e6
joint3b	python cases.py joint dim=3 nx=1 ny=1 T=2 h=.2,.1,.05 sch=C / ratio=1 / ratio=1e6
passes	python cases.py joint ratio=1e6 T=4 ref=0 h=.8,.4,.2,.1 / start=0 / start=b / start=d / start=b accel=4 / start=d accel=4 / damp=.5 / tan=full / start=d tan=full / sch=C / sch=C accel=4 / sch=C tan=full
passes1	python cases.py joint ratio=1 T=4 ref=0 h=.8,.4,.2,.1 / start=0 / start=b / start=d / start=b accel=4 / tan=full / sch=C / sch=C accel=4
onepass	python cases.py joint T=4 ref=0 h=.4,.2,.1,.05 / maxp=1 / maxp=2 / maxp=3 / maxp=1 sch=C / maxp=2 sch=C / maxp=1 ratio=1e6 / maxp=2 ratio=1e6 / maxp=1 ratio=1e6 sch=C / maxp=2 ratio=1e6 sch=C / maxp=1 ratio=1e6 sch=C start=0
elem	python cases.py block frame=0 mean=1 nx=1 ny=1 v=0 ref=0 T=8 h=.1,.2,.4,.8 / e=1 / e=1e-1 / e=1e-2 / e=1e-3 / e=1e-3 accel=4 / e=1e-3 tan=full / e=1e-3 sch=C / e=1e-3 start=d
rod2	python cases.py rod nx=10 e=.05 T=4 h=.1,.05,.025 / v=.5 / v=.5 sch=C / v=1.5 / v=1.5 sch=C / v=1.5 spin=3 / v=1.5 spin=3 sch=C / v=1.5 K=inf
rodctl	python cases.py rod nx=10 e=.05 T=4 h=.1,.05,.025 frame=0 sch=C / v=.5 / v=1.5
rod3a	python cases.py rod dim=3 nx=6 e=.05 T=2 h=.1,.05 ref=8 / v=1.
rod3b	python cases.py rod dim=3 nx=6 e=.05 T=2 h=.1,.05 ref=8 sch=C / v=1.
grade2	python cases.py grade nx=8 ny=1 T=4 h=.2,.1,.05 / ratio=100 / ratio=1e4 / ratio=1e6 / ratio=1e6 sch=C
block2	python cases.py block nx=3 ny=3 e=.5 T=2 h=.1,.05 / K=1 / K=100 / K=1e4 / K=1e6 / K=inf
block2c	python cases.py block nx=3 ny=3 e=.5 T=2 h=.1,.05 sch=C / K=1 / K=100 / K=1e4 / K=1e6 / K=inf
block3	python cases.py block dim=3 nx=2 ny=1 e=.5 T=1 h=.1,.05 / K=1 / K=1e4 / K=inf / K=1 sch=C / K=inf sch=C
invert	python cases.py block nx=2 ny=2 e=.5 T=1 h=.1,.05,.025 ref=4 v=8 / K=1 / K=10 / K=1 sch=C / K=10 sch=C / K=1 K1=.5 / K=10 K1=.5 / K=1 K1=.5 sch=C
invert2	python cases.py block nx=2 ny=2 e=.5 T=1 h=.1,.05,.025 ref=4 v=4 / K=1 / K=10 / K=1 sch=C / K=1 K1=.5 / K=1 K1=.5 sch=C
limit	python limit.py
turns2	python cases.py spinrod nx=6 e=.05 v=.3 spin=1 T=62.83185307179586 ref=2 h=.3141592653589793,.15707963267948966,.07853981633974483,.039269908169872414,.019634954084936207
turns2c	python cases.py spinrod nx=6 e=.05 v=.3 spin=1 sch=C T=62.83185307179586 ref=2 h=.3141592653589793,.15707963267948966,.07853981633974483,.039269908169872414,.019634954084936207
turnsctl	python cases.py spinrod nx=6 e=.05 v=.3 spin=1 sch=C frame=0 T=62.83185307179586 ref=2 h=.3141592653589793,.15707963267948966,.07853981633974483,.039269908169872414,.019634954084936207
turns3	python cases.py spinrod dim=3 nx=3 e=.05 v=.3 spin=1 T=62.83185307179586 ref=2 h=.3141592653589793,.15707963267948966,.07853981633974483,.039269908169872414
f32a	python cases.py joint T=4 ref=0 h=.1,.05 f32=1 / ratio=1 / ratio=100 / ratio=1e4 / ratio=1e6 / ratio=1e6 tol=3e-5 / ratio=1e4 sch=C / ratio=1e6 sch=C
f32b	python cases.py spinrod nx=6 v=.3 ref=0 T=62.83185307179586 h=.15707963267948966,.019634954084936207 f32=1 / e=.05 / e=1e-3 / e=1e-5 / e=.05 sch=C / e=.05 K=1e6
f32c	python cases.py grade nx=8 ny=1 ref=0 T=4 h=.1 f32=1 / ratio=100 / ratio=1e4 / ratio=1e6
