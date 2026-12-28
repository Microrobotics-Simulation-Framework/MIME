r7box-q1	python rul.py q1.json scene=tny rho=1000 dt=.05 T=.5 h=.25 twin=1:.5 every=1
r7box-q2	python rul.py q2.json scene=tny rho=1000 dt=.025 T=.5 h=.25 twin=1:.5 every=1
r7box-q3	python rul.py q3.json scene=tny rho=100 dt=.05 T=.5 h=.25 twin=1:.5 every=1
r7box-q4	python sw.py scene=tny,sec rho=1000,100 dt=.05 v=old h=.5
