n1	python -W ignore run.py a.json gap=0.1 org=31 && python -W ignore run.py t.json gap=0.1 org=31 bits=16 && NQ=6 python -W ignore rimrun.py b.json 0.1 3 0.5 1 1
n2	python -W ignore run.py a.json gap=0.01 org=31 && python -W ignore run.py t.json gap=0.01 org=31 bits=16 && NQ=6 python -W ignore rimrun.py b.json 0.01 5 0.5 1 1
n3	python -W ignore run.py a.json gap=0.1 org=33 && python -W ignore run.py t.json gap=0.1 org=33 bits=16 && NQ=6 python -W ignore rimrun.py b.json 0.1 3 0.5 1 3
n4	python -W ignore run.py a.json gap=0.01 org=33 && python -W ignore run.py t.json gap=0.01 org=33 bits=16 && NQ=6 python -W ignore rimrun.py b.json 0.01 5 0.5 1 3
