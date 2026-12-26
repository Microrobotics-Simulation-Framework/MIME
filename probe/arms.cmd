wa1	python -W ignore cause.py x1.json gap=0.1 h=1 fix=0.001p plan=2:1:l,3:2:l && python -W ignore cause.py x1.json gap=0.1 h=1 fix=0.0001p plan=2:1:l,3:2:l && python -W ignore cause.py y1.json gap=0.1 h=0.75 fix=0.001p plan=2:1:l,3:2:l && python -W ignore cause.py y1.json gap=0.1 h=0.75 fix=0.0001p plan=2:1:l,3:2:l
wa6	python -W ignore cause.py a.json gap=0.1 h=0.5 fix=0.001p plan=2:1:l,3:2:l most=110
wa7	python -W ignore cause.py a.json gap=0.1 h=0.5 fix=0.0001p plan=2:1:l,3:2:l most=110
wb1	python -W ignore cause.py x1.json gap=0.01 h=1 fix=0.001p plan=2:1:l,3:2:l && python -W ignore cause.py x1.json gap=0.01 h=1 fix=0.0001p plan=2:1:l,3:2:l && python -W ignore cause.py y1.json gap=0.01 h=0.75 fix=0.001p plan=2:1:l,3:2:l && python -W ignore cause.py y1.json gap=0.01 h=0.75 fix=0.0001p plan=2:1:l,3:2:l
wb6	python -W ignore cause.py a.json gap=0.01 h=0.5 fix=0.001p plan=2:1:l,3:2:l most=110
wb7	python -W ignore cause.py a.json gap=0.01 h=0.5 fix=0.0001p plan=2:1:l,3:2:l most=110
e31	python -W ignore cause.py a.json h=1 n=7 org=31 plan=3:2:l tol=1e-6 && python -W ignore cause.py b.json h=0.75 n=7 org=31 plan=3:2:l tol=1e-6
e31h	python -W ignore cause.py a.json h=0.5 n=7 org=31 plan=3:2:l tol=1e-6
e32	python -W ignore cause.py a.json h=1 n=7 org=32 plan=3:2:l tol=1e-6 && python -W ignore cause.py b.json h=0.75 n=7 org=32 plan=3:2:l tol=1e-6
e32h	python -W ignore cause.py a.json h=0.5 n=7 org=32 plan=3:2:l tol=1e-6
