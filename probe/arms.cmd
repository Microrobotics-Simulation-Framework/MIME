a1p	python -W ignore cause.py a.json gap=0.1 h=1 rich=0 slow=3 plan=2:1:l,2:1:x,2:1:o,3:1:l,3:2:l,2:1:l:64
a1m	python -W ignore cause.py a.json gap=0.1 h=1 slow=3 plan=2:1:l,3:1:l,3:2:l,2:1:x,2:1:o most=200
a1g	python -W ignore cause.py a.json gap=0.1 h=1 fix=1p slow=2 plan=2:1:l,3:2:l,3:1:l && python -W ignore cause.py b.json gap=0.1 h=1 fix=0.01p plan=2:1:l,3:2:l && python -W ignore cause.py c.json gap=0.1 h=1 fix=1 plan=2:1:l
a3p	python -W ignore cause.py a.json gap=0.1 h=0.75 rich=0 slow=3 plan=2:1:l,2:1:x,2:1:o,3:1:l,3:2:l,2:1:l:64
a3m	python -W ignore cause.py a.json gap=0.1 h=0.75 slow=3 plan=2:1:l,3:1:l,3:2:l,2:1:x,2:1:o most=200
a3g	python -W ignore cause.py a.json gap=0.1 h=0.75 fix=1p slow=2 plan=2:1:l,3:2:l,3:1:l && python -W ignore cause.py b.json gap=0.1 h=0.75 fix=0.01p plan=2:1:l,3:2:l && python -W ignore cause.py c.json gap=0.1 h=0.75 fix=1 plan=2:1:l
b1p	python -W ignore cause.py a.json gap=0.01 h=1 rich=0 slow=3 plan=2:1:l,2:1:x,2:1:o,3:1:l,3:2:l,2:1:l:64
b1m	python -W ignore cause.py a.json gap=0.01 h=1 slow=3 plan=2:1:l,3:1:l,3:2:l,2:1:x,2:1:o most=200
b1g	python -W ignore cause.py a.json gap=0.01 h=1 fix=1p slow=2 plan=2:1:l,3:2:l,3:1:l && python -W ignore cause.py b.json gap=0.01 h=1 fix=0.01p plan=2:1:l,3:2:l && python -W ignore cause.py c.json gap=0.01 h=1 fix=1 plan=2:1:l
b3p	python -W ignore cause.py a.json gap=0.01 h=0.75 rich=0 slow=3 plan=2:1:l,2:1:x,2:1:o,3:1:l,3:2:l,2:1:l:64
b3m	python -W ignore cause.py a.json gap=0.01 h=0.75 slow=3 plan=2:1:l,3:1:l,3:2:l,2:1:x,2:1:o most=200
b3g	python -W ignore cause.py a.json gap=0.01 h=0.75 fix=1p slow=2 plan=2:1:l,3:2:l,3:1:l && python -W ignore cause.py b.json gap=0.01 h=0.75 fix=0.01p plan=2:1:l,3:2:l && python -W ignore cause.py c.json gap=0.01 h=0.75 fix=1 plan=2:1:l
