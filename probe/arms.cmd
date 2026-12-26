b1	python -W ignore run.py a.json scene=ball gap=0.1 org=31 sub=1,4 again=7 && python -W ignore run.py b.json scene=ball gap=0.1 org=32 sub=1,4
b2	python -W ignore run.py a.json scene=ball gap=0.01 org=31 sub=1,4 again=7 && python -W ignore run.py b.json scene=ball gap=0.01 org=32 sub=1,4
c1	python -W ignore run.py a.json scene=cube gap=0.1 org=31 sub=1,4 again=7 && python -W ignore run.py b.json scene=cube gap=0.1 org=32 sub=1,4 && python -W ignore run.py c.json scene=cube gap=0.1 org=33 sub=1,4
c2	python -W ignore run.py a.json scene=cube gap=0.01 org=31 sub=1,4 again=7 && python -W ignore run.py b.json scene=cube gap=0.01 org=32 sub=1,4 && python -W ignore run.py c.json scene=cube gap=0.01 org=33 sub=1,4
d1	python -W ignore run.py a.json scene=two gap=0.1 gap2=0.1 org=31 sub=1,4 again=7 && python -W ignore run.py b.json scene=two gap=0.1 gap2=0.1 org=32 sub=1,4
d2	python -W ignore run.py a.json scene=two gap=0.1 gap2=0.03 org=31 sub=1,4 again=7 && python -W ignore run.py b.json scene=two gap=0.1 gap2=0.03 org=32 sub=1,4
g1	python -W ignore run.py a.json gap=0.1 org=31 sub=1,4 && python -W ignore run.py b.json gap=0.1 org=32 sub=1,4
g2	python -W ignore run.py a.json gap=0.01 org=31 sub=1,4 && python -W ignore run.py b.json gap=0.01 org=32 sub=1,4
g3	python -W ignore run.py a.json gap=0.01 org=33 sub=1,4 && python -W ignore run.py b.json gap=0.01 org=34 sub=1,4
g4	python -W ignore run.py a.json gap=0.03 org=31 sub=1,4 && python -W ignore run.py b.json gap=0.03 org=32 sub=1,4
