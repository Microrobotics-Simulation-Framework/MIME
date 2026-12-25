r1	python ref.py joint T=.5 ratio=100 nx=2 ny=1 h=.025,.0125,.00625,.003125 ref=8000
r2	python ref.py block dim=3 T=.5 e=.5 K=100 K1=.5 v=2 nx=1 ny=1 h=.025,.0125,.00625,.003125 ref=4000
r3	python ref.py spinrod dim=3 T=1 e=.1 nx=4 spin=3 h=.025,.0125,.00625,.003125 ref=10000
r4	python ref.py grade T=.5 ratio=100 nx=4 ny=1 h=.025,.0125,.00625,.003125 ref=8000
