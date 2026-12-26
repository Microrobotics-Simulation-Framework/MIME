va1	python -W ignore cause.py x0.json gap=0.1 h=1 fix=1v plan=2:1:l,3:2:l && python -W ignore cause.py x1.json gap=0.1 h=1 fix=0.01v plan=2:1:l,3:2:l && python -W ignore cause.py y0.json gap=0.1 h=0.75 fix=1v plan=2:1:l,3:2:l && python -W ignore cause.py y1.json gap=0.1 h=0.75 fix=0.01v plan=2:1:l,3:2:l
va2	python -W ignore cause.py x.json gap=0.1 h=1 fix=0.001p plan=2:1:l,3:2:l && python -W ignore cause.py y.json gap=0.1 h=0.75 fix=0.001p plan=2:1:l,3:2:l
va5	python -W ignore cause.py a.json gap=0.1 h=0.5 fix=1v plan=2:1:l,3:2:l most=110 slow=2
va6	python -W ignore cause.py a.json gap=0.1 h=0.5 fix=0.01v plan=2:1:l,3:2:l most=110 slow=0
vb1	python -W ignore cause.py x0.json gap=0.01 h=1 fix=1v plan=2:1:l,3:2:l && python -W ignore cause.py x1.json gap=0.01 h=1 fix=0.01v plan=2:1:l,3:2:l && python -W ignore cause.py y0.json gap=0.01 h=0.75 fix=1v plan=2:1:l,3:2:l && python -W ignore cause.py y1.json gap=0.01 h=0.75 fix=0.01v plan=2:1:l,3:2:l
vb2	python -W ignore cause.py x.json gap=0.01 h=1 fix=0.001p plan=2:1:l,3:2:l && python -W ignore cause.py y.json gap=0.01 h=0.75 fix=0.001p plan=2:1:l,3:2:l
vb5	python -W ignore cause.py a.json gap=0.01 h=0.5 fix=1v plan=2:1:l,3:2:l most=110 slow=2
vb6	python -W ignore cause.py a.json gap=0.01 h=0.5 fix=0.01v plan=2:1:l,3:2:l most=110 slow=0
