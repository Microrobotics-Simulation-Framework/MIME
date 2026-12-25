pj2	python cases.py joint nx=2 ny=1 ratio=1e6 T=2 ref=0 maxp=150 h=.4,.2,.1 / v=1 / v=2 / v=4 / v=8
pj2i	python cases.py joint nx=2 ny=1 ratio=1e6 T=2 ref=0 maxp=300 inner=.1 h=.4,.2,.1 / v=1 / v=2 / v=4 / v=8
pj2d	python cases.py joint nx=2 ny=1 ratio=1e6 T=2 ref=0 maxp=600 inner=.1 damp=.5 h=.4,.2,.1 / v=2 / v=4 / v=8
pj2f	python cases.py joint nx=2 ny=1 ratio=1e6 T=2 ref=0 maxp=150 h=.4,.2,.1 / tan=full v=1 / tan=full v=2 / tan=full v=4 / accel=4 v=1 / accel=4 v=2 / accel=4 v=4 / accel=4 v=8
pj2c	python cases.py joint nx=2 ny=1 ratio=1e6 T=2 ref=0 maxp=300 sch=C h=.4,.2,.1 / v=1 / v=4 / v=8 / v=4 inner=.1 / v=8 inner=.1
pj3	python cases.py joint dim=3 nx=1 ny=1 ratio=1e6 T=2 ref=0 maxp=150 h=.4,.2,.1 / v=1 / v=2 / v=4 / v=1 sch=C / v=4 sch=C
pj3i	python cases.py joint dim=3 nx=1 ny=1 ratio=1e6 T=2 ref=0 maxp=300 inner=.1 h=.4,.2,.1 / v=1 / v=2 / v=4 / v=1 sch=C / v=4 sch=C
pg	python cases.py grade nx=8 ny=1 T=4 ref=0 maxp=150 h=.4,.2,.1,.05 / ratio=1e2 / ratio=1e4 / ratio=1e6 / ratio=1e6 v=3 / ratio=1e6 v=3 accel=4 / ratio=1e6 v=3 sch=C
pgi	python cases.py grade nx=8 ny=1 T=4 ref=0 maxp=300 inner=.1 h=.4,.2,.1,.05 / ratio=1e4 / ratio=1e6 / ratio=1e6 v=3 / ratio=1e6 v=3 damp=.5
pr	python cases.py rod nx=10 e=.05 T=4 ref=0 maxp=150 h=.2,.1,.05 / v=1.5 / v=4 / v=4 spin=5 / v=4 inner=.1 / e=.005 v=1.5 / e=.005 v=1.5 inner=.1
inva	python cases.py block nx=2 ny=2 e=.5 T=1 h=.1,.05,.025 ref=0 maxp=150 K=1 / v=8 / v=8 sch=C / v=8 K1=.5 / v=8 K1=.5 sch=C / v=16 / v=16 sch=C / v=16 K1=.5 / v=16 K1=.5 sch=C
invb	python cases.py block nx=2 ny=2 e=.5 T=1 h=.1,.05,.025 ref=0 maxp=300 K=1 inner=.1 / v=8 / v=8 sch=C / v=16 / v=16 sch=C
f32	python cases.py joint T=4 ref=0 h=.1,.05 f32=1 maxp=30 / ratio=1e2 / ratio=1e4 / ratio=1e6 / ratio=1e6 sch=C / ratio=1e6 tol=1e-4 / ratio=1e4 tol=3e-5
f32g	python cases.py grade nx=8 ny=1 ref=0 T=4 h=.1,.05 f32=1 maxp=30 / ratio=100 / ratio=1e4 / ratio=1e6 / ratio=1e6 tol=1e-4
order	python cases.py joint nx=2 ny=1 T=.5 ref=4 h=.05,.025,.0125,.00625,.003125 / ratio=1 / ratio=1 sch=C / ratio=100 / ratio=100 sch=C
order3	python cases.py rod dim=3 nx=4 e=.1 T=1 ref=4 h=.05,.025,.0125,.00625 / v=1 / v=1 sch=C
redo	python cases.py joint T=4 h=.2,.1,.05 / ratio=1e6 / ratio=1e6 sch=C
redog	python cases.py grade nx=8 ny=1 T=4 h=.1,.05,.025 / ratio=1e4 / ratio=1e6
