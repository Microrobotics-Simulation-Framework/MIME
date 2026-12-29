t0	for s in fring1 fring2; do NT=4 python -W ignore truth.py $s 2 .28; NT=4 python -W ignore truth.py $s 1.6 .21; done
t1	for s in fcaps ftail; do NT=4 python -W ignore truth.py $s 2 .25; NT=4 python -W ignore truth.py $s 1.6 .18; done
t2	NT=4 python -W ignore truth.py fmagball 2 .35; NT=4 python -W ignore truth.py fmagball 1.6 .24
t3	NT=4 python -W ignore truth.py fmagrod 2 .25; NT=4 python -W ignore truth.py fmagrod 1.7 .19
