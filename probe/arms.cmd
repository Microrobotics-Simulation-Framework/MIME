boxg1	env GAM=1 GAMP=2 python flow.py box 3,4,6,8 .2
boxg01	env GAM=.1 GAMP=2 python flow.py box 3,4,6,8 .2
edge3g1	env GAM=1 GAMP=2 python flow.py edge 4,6,8 3
edge3g01	env GAM=.1 GAMP=2 python flow.py edge 4,6,8 3
box10	python flow.py box 10 .2
fd3	python fade.py 2,4 .15 3 1e-8 1 .5
fd4	python fade.py 2,4 .15 4 1e-8 1 .5
fdg	env GAM=1 GAMP=2 python fade.py 2,4 .15 3 1e-8 1 .5
blk4	python t4.py 4 1e-9,1e-5,1e-4,1e-3,1e-2
drop5	python fade.py 5 .15 3 1e-8 1.1 .55
