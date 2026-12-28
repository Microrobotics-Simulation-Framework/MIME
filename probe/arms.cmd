o1	for s in floorblock-545696 sideblock-545696 cornerblock-545696; do python -W ignore frun.py $s old=1; done
o2	for s in floorsheet-545696 cornersheet-545696; do python -W ignore frun.py $s old=1; done
o3	for s in midsheet-545696 floorblock-853973 cornerblock-853973; do python -W ignore frun.py $s old=1; done
o4	python -W ignore frun.py pair-545696 old=1
o5	python -W ignore frun.py ghosttilt-853973 old=1
s1	python -W ignore smooth.py slide 0 6 0 .3 7
s2	python -W ignore smooth.py slide 0 6 .35 .65 7
s3	python -W ignore smooth.py slide 0 6 .7 1 7
t1	python -W ignore smooth.py turn 0 6 -.03 0 7
t2	python -W ignore smooth.py turn 0 6 .005 .03 6
e1	python -W ignore smooth.py edge slide 0 6 0 1 41 4
e2	python -W ignore smooth.py edge turn 0 6 -.04 .04 41 4
e3	python -W ignore smooth.py edge slide 0 5 0 1 41 4
l1	python -W ignore smooth.py level 0 6
