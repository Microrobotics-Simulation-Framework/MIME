b1	for s in ball1 ball2 caps1 caps2; do python -W ignore run.py $s n=6 top=8; done
b2	for s in tail1 tail2 tail3; do python -W ignore run.py $s n=6 top=8; done
b3	python -W ignore run.py blob1 n=6 top=8; python -W ignore run.py blob2 n=6 top=8
b4	python -W ignore run.py ring n=6 top=8; python -W ignore run.py ring h=.5 n=6 top=7
b5	python -W ignore run.py tail1 h=.5 n=6 top=7; python -W ignore run.py headoff h=.5 n=6 top=7
b6	python -W ignore run.py blob1 h=.5 n=6 top=7
j1	for s in magball magrod headon headoff twosoft; do python -W ignore run.py $s n=6 top=8; done
j2	python -W ignore run.py magball hb=.25 n=7 top=8
j3	python -W ignore run.py magrod hb=.25 n=7 top=8
j4	for s in headon headoff twosoft; do python -W ignore run.py $s hb=.25 n=6 top=7; done
j5	python -W ignore run.py magrod h=.5 n=6 top=7
l1	for s in lawblock lawtail; do python -W ignore run.py $s n=6 top=8; done
l2	python -W ignore run.py lawblock h=.5 n=6 top=7
l3	python -W ignore run.py lawtail h=.5 n=6 top=7
