t0	python -W ignore soft3.py sheet-1-0.1-0-0.1-0
t1	for s in sheet-100-0.1-0-0.1-0 sheet-10000-0.1-0-0.1-0; do python -W ignore soft3.py $s; done
t2	for s in sheet-1-0.1-3.0-0.1-0 sheet-100-0.1-3.0-0.1-0; do python -W ignore soft3.py $s; done
t3	for s in sheet-10000-0.1-3.0-0.1-0 sheet-10000-0.1-3.0-None-0; do python -W ignore soft3.py $s; done
t4	for s in sheet-1-0.05-3.0-0.1-0 sheet-100-0.05-3.0-0.1-0; do python -W ignore soft3.py $s; done
t5	for s in sheet-10000-0.05-3.0-0.1-0; do python -W ignore soft3.py $s; done
t6	for s in sheet-100-0.05-0-None-0 sheet-10000-0.05-0-None-0; do python -W ignore soft3.py $s; done
