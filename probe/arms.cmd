v1	python -W ignore run.py a.json gap=0.1 org=31 n=7 && python -W ignore run.py t.json gap=0.1 org=31 n=7 thin=5 again=9 && NQ=6 python -W ignore rimrun.py b.json 0.1 3 0.5 1 1
v2	python -W ignore run.py a.json gap=0.01 org=31 n=7 && python -W ignore run.py t.json gap=0.01 org=31 n=7 thin=5 again=9 && NQ=6 python -W ignore rimrun.py b.json 0.01 5 0.5 1 1
v3	python -W ignore run.py a.json gap=0.1 org=32 n=7 && python -W ignore run.py t.json gap=0.1 org=32 n=7 thin=5 again=9 && NQ=6 python -W ignore rimrun.py b.json 0.1 3 0.5 1 2
v4	python -W ignore run.py a.json gap=0.01 org=32 n=7 && python -W ignore run.py t.json gap=0.01 org=32 n=7 thin=5 again=9 && NQ=6 python -W ignore rimrun.py b.json 0.01 5 0.5 1 2
v5	python -W ignore run.py a.json gap=0.1 org=33 n=7 && python -W ignore run.py t.json gap=0.1 org=33 n=7 thin=5 again=9 && NQ=6 python -W ignore rimrun.py b.json 0.1 3 0.5 1 3
v6	python -W ignore run.py a.json gap=0.01 org=33 n=7 && python -W ignore run.py t.json gap=0.01 org=33 n=7 thin=5 again=9 && NQ=6 python -W ignore rimrun.py b.json 0.01 5 0.5 1 3
w1	python -W ignore run.py n6.json gap=0.1 org=33 n=6 again=9 && python -W ignore run.py n8.json gap=0.1 org=33 n=8 again=10 && python -W ignore run.py n5.json gap=0.1 org=33 n=5 beta=2 again=9
