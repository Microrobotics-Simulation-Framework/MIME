b6	NT=4 python -W ignore truth.py ring 2 .28; NT=4 python -W ignore truth.py ring 1.6 .21
j1	NT=4 python -W ignore truth.py magball 2 .35; NT=4 python -W ignore truth.py magball 1.6 .24
j2	NT=4 python -W ignore truth.py magrod 2 .25; NT=4 python -W ignore truth.py magrod 1.7 .19
j3	for s in headon headoff; do NT=4 python -W ignore truth.py $s 2 .25; NT=4 python -W ignore truth.py $s 1.6 .18; done
j4	NT=4 python -W ignore truth.py twosoft 2 .25; NT=4 python -W ignore truth.py twosoft 1.6 .18; NT=4 python -W ignore truth.py lawtail 2 .25; NT=4 python -W ignore truth.py lawtail 1.6 .18
l1	NT=4 python -W ignore truth.py lawblock 2 .35; HEDGE=.03 NT=4 python -W ignore truth.py lawblock 1.6 .25
