a1	for s in tfloor-100-0-0.35-0.1-0 tfloor-100-0-0.35-0.5-0 block-100-0.35-0 block-100-0.35-1000; do python -W ignore run.py $s; done
a2	for s in floor-100-0.1-0 ceil-100-0.1-0 side-100-0.1-0 side-100-0.5-0; do python -W ignore run.py $s; done
a3	python -W ignore run.py ghost-100-1000-0.1
a4	python -W ignore run.py ghost-100-0-0.1; python -W ignore run.py ghostsheet-100-0-0.1
a5	python -W ignore run.py two-100-10-0.03-0 top=8
a6	python -W ignore run.py two-100-10-0.01-0 n=8 top=8
a7	for s in floor-100-0.88 floor-100-0.895 floor-100-0.905 floor-100-0.92; do python -W ignore run.py $s-1000 n=6 top=6; python -W ignore run.py $s-0 n=6 top=6; done
r1	python -W ignore run.py press-100-0.1-0 pl=.75
r2	python -W ignore run.py sheet-100-0.1-0-0.1-0; python -W ignore run.py cant-100-0
r3	python -W ignore run.py sheet-100-0.1-3.0-0.1-0
r4	python -W ignore run.py block-100-0.35-10000
r5	python -W ignore run.py sheet-100-0.1-3.0-0.1-10000
j1	python -W ignore jump.py 0 0 11
j2	python -W ignore jump.py 0 11 21
j3	python -W ignore jump.py 1000 0 7 5
j4	python -W ignore jump.py 1000 7 14 5
j5	python -W ignore jump.py 1000 14 21 5
