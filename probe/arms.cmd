h1	export NT=4 CS=1; GRADE=.7 python -W ignore truth.py helix 2.5 .5; GRADE=.5 python -W ignore truth.py helix 2.5 .3; GRADE=.5 CS=1.3 python -W ignore truth.py helix 2.2 .27
k1	for r in kball1 kball10000; do NT=4 python -W ignore truth.py $r 2 .5; done
