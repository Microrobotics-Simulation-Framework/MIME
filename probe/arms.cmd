z1	for s in 1 100; do python -W ignore soft3.py block-$s-0.35-10000 h=.5; done
z2	python -W ignore soft3.py sheet-100-0.1-3.0-0.1-0 h=.5
z3	python -W ignore soft3.py sheet-100-0.05-0-None-0 h=.5
