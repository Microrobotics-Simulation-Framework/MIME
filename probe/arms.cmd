w1	python sweep.py ADD own .125 .75 1 0 80; python sweep.py ADD own .125 .75 1 2000 60
w2	python sweep.py ADD inner .125 .75 1 0 80; python sweep.py ADD inner .125 .75 1 2000 60
w3	python sweep.py ADD own .125 .75 .5 0 60
w4	python sweep.py ADD own .125 3 1 0 16 4
w5	python sweep.py ADD inner .125 3 1 0 16 4
w6	python sweep.py ADD own .125 3 1 2000 12 3
w7	python addmove.py FADE x .25 .8 1 .0125 100; python addmove.py FADE x .25 .8 1 .025 100
w8	python addmove.py ADD own .125 .75 1 .025 100
