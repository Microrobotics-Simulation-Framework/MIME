t1	python -W ignore smooth.py turn 0 8 -.005 0 2
t2	python -W ignore smooth.py turn 0 8 .005 .01 2
t3	python -W ignore smooth.py turn 0 8 .02 .03 2
k1	for o in 0 1; do python -W ignore frun.py floorblock-853973 n=5 top=5 old=$o tag=cost-floorblock-$o; done
k2	for o in 0 1; do python -W ignore frun.py midsheet-545696 n=5 top=5 old=$o tag=cost-midsheet-$o; done
k3	for o in 0 1; do python -W ignore frun.py two-100-10-0.1-0 n=5 top=5 old=$o tag=cost-two-$o; done
