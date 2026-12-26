y1	python -W ignore cause.py a.json gap=0.1 h=1 rich=0 fix=1p slow=2 plan=2:1:l,2:1:x,2:1:o && python -W ignore cause.py b.json gap=0.1 h=0.75 rich=0 fix=1p slow=2 plan=2:1:l,2:1:x,2:1:o
y2	python -W ignore cause.py a.json gap=0.1 h=0.5 rich=0 fix=1p slow=2 plan=2:1:l
y3	python -W ignore cause.py a.json gap=0.1 h=0.5 rich=0 fix=1p cols=0 plan=2:1:x
y4	python -W ignore cause.py a.json gap=0.1 h=1 fix=1 slow=2 plan=2:1:l,2:1:x,2:1:o && python -W ignore cause.py b.json gap=0.1 h=0.75 fix=1 slow=2 plan=2:1:l,2:1:x,2:1:o
y5	python -W ignore cause.py a.json gap=0.1 h=0.5 fix=1 slow=2 plan=2:1:l
s1	python -W ignore cause.py a.json gap=0.1 h=1 rich=0 slow=3 smo=1 plan=2:1:l && python -W ignore cause.py b.json gap=0.1 h=1 rich=0 slow=3 smo=4 plan=2:1:l
s2	python -W ignore cause.py a.json gap=0.1 h=1 slow=3 smo=1 plan=2:1:l && python -W ignore cause.py b.json gap=0.1 h=1 slow=3 smo=4 plan=2:1:l
s3	python -W ignore cause.py a.json gap=0.1 h=0.75 rich=0 slow=3 smo=1 plan=2:1:l && python -W ignore cause.py b.json gap=0.1 h=0.75 slow=3 smo=1 plan=2:1:l
s4	python -W ignore cause.py a.json gap=0.1 h=0.75 rich=0 slow=3 smo=4 plan=2:1:l
s5	python -W ignore cause.py a.json gap=0.1 h=0.5 rich=0 slow=2 smo=1 plan=2:1:l
s6	python -W ignore cause.py a.json gap=0.1 h=0.5 rich=2 slow=2 smo=1 plan=2:1:l most=170
