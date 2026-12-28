x1	python -W ignore soft3.py press-100-0.1-10000 pl=.75
x2	python -W ignore soft3.py press-1-0.1-10000 pl=.75
x3	python -W ignore soft3.py press-10000-0.1-10000 pl=.75
x4	python -W ignore soft3.py press-100-0.1-1000 pl=.75
x5	python -W ignore soft3.py press-1-0.1-1000 pl=.75
x6	for s in sheet-1-0.05-0-None-0 sheet-100-0.05-0-None-0 sheet-10000-0.05-0-None-0; do python -W ignore soft3.py $s; done
x7	for s in sheet-1-0.1-0-None-0 sheet-100-0.1-0-None-0 sheet-10000-0.1-0-None-0; do python -W ignore soft3.py $s; done
