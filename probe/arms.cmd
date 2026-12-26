a1	python -W ignore run.py a.json gap=0.1 org=31 again=7 && NQ=6 python -W ignore rimrun.py b.json 0.1 3 0.5 1 1
b1	python -W ignore run.py a.json gap=0.01 org=31 again=7 && NQ=6 python -W ignore rimrun.py b.json 0.01 5 0.5 1 1
a2	python -W ignore run.py a.json gap=0.1 org=32 again=7 && NQ=6 python -W ignore rimrun.py b.json 0.1 3 0.5 1 2
b2	python -W ignore run.py a.json gap=0.01 org=32 again=7 && NQ=6 python -W ignore rimrun.py b.json 0.01 5 0.5 1 2
a3	python -W ignore run.py a.json gap=0.1 org=33 again=7 && NQ=6 python -W ignore rimrun.py b.json 0.1 3 0.5 1 3
b3	python -W ignore run.py a.json gap=0.01 org=33 again=7 && NQ=6 python -W ignore rimrun.py b.json 0.01 5 0.5 1 3
c1	NQ=6 python -W ignore rimrun.py b.json 0.1 4 0.5 1 1 && NQ=6 python -W ignore rimrun.py c.json 0.1 4 0.5 1 3
c2	NQ=6 python -W ignore rimrun.py b.json 0.01 6 0.5 1 1
c3	NQ=6 python -W ignore rimrun.py b.json 0.01 6 0.5 1 3
d1	python -W ignore run.py a.json gap=0.1 org=31 bits=16 && python -W ignore run.py b.json gap=0.01 org=31 bits=16
d2	python -W ignore run.py a.json gap=0.1 org=31 thin=3 again=7 && python -W ignore run.py b.json gap=0.01 org=31 thin=3 again=7 && python -W ignore run.py c.json gap=0.1 org=31 thin=4 again=7 && python -W ignore run.py d.json gap=0.01 org=31 thin=4 again=7
d3	python -W ignore run.py a.json gap=0.1 org=31 win=0.5,3 again=7 && python -W ignore run.py b.json gap=0.01 org=31 win=0.5,3 again=7
