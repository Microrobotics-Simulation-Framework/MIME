b1	export CS=3 GRADE=.3; for s in caps1 caps2; do NT=4 python -W ignore truth.py $s 1.4 .2; done
b3	export CS=3 GRADE=.3; NT=4 python -W ignore truth.py tail1 1.4 .2
b4	export CS=3 GRADE=.3; NT=4 python -W ignore truth.py tail2 1.4 .2
b5	for s in blob1 blob2; do NT=4 python -W ignore truth.py $s 1.3 .2; done; NT=4 python -W ignore truth.py ball1 1.3 .2
b6	export CS=3 GRADE=.3; NT=4 python -W ignore truth.py ring 1.4 .2
j1	NT=4 python -W ignore truth.py magball 1.4 .17
j2	export CS=3 GRADE=.3; NT=4 python -W ignore truth.py magrod 1.4 .2
j3	export CS=3 GRADE=.3; NT=4 python -W ignore truth.py headon 1.4 .2
j4	export CS=3 GRADE=.3; NT=4 python -W ignore truth.py headoff 1.4 .2
j5	export CS=3 GRADE=.3; NT=4 python -W ignore truth.py twosoft 1.4 .2
l1	export CS=3 GRADE=.3; NT=4 python -W ignore truth.py lawtail 1.4 .2
m1	for s in mt0 mt1 mt2 mt3 mt4; do NT=4 python -W ignore truth.py $s 2 .4; done
