near1	python -B stepsw.py 1 v8,w8,v12,w12,v16,w16 near=1 how=1
side1-w8	python -B stepsw.py 1 w8 near=side how=1
side1-w12	python -B stepsw.py 1 w12 near=side how=1
side1-w16	python -B stepsw.py 1 w16 near=side how=1
side1-v8	python -B stepsw.py 1 v8 near=side how=1
scan1-0	python -B stepsw.py 1 w8,w12,w16 scan=60 part=0:4 how=1
scan1-1	python -B stepsw.py 1 w8,w12,w16 scan=60 part=1:4 how=1
scan1-2	python -B stepsw.py 1 w8,w12,w16 scan=60 part=2:4 how=1
scan1-3	python -B stepsw.py 1 w8,w12,w16 scan=60 part=3:4 how=1
near2	python -B stepsw.py 2 v8,w8,v12,w12,v16,w16 near=1 how=1
side2-w8	python -B stepsw.py 2 w8 near=side how=1
side2-w12	python -B stepsw.py 2 w12 near=side how=1
side2-w16	python -B stepsw.py 2 w16 near=side how=1
side2-v8	python -B stepsw.py 2 v8 near=side how=1
scan2-0	python -B stepsw.py 2 w8,w12,w16 scan=60 part=0:4 how=1
scan2-1	python -B stepsw.py 2 w8,w12,w16 scan=60 part=1:4 how=1
scan2-2	python -B stepsw.py 2 w8,w12,w16 scan=60 part=2:4 how=1
scan2-3	python -B stepsw.py 2 w8,w12,w16 scan=60 part=3:4 how=1
first1	python -B stepsw.py 1 v8 near=side first=1
