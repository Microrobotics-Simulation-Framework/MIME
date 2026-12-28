q1	for g in 0.1 0.03 0.01; do python -W ignore frun.py two-100-10-$g-0 n=7 top=7 hb=1. tag=two-$g-hb1; done
q2	python -W ignore frun.py floorblock-545696 n=6 top=6 hb=1. tag=floorblock-545696-hb1; python -W ignore frun.py cornerblock-545696 n=6 top=6 hb=1. tag=cornerblock-545696-hb1
q3	python -W ignore frun.py pairone-545696 n=6 top=6 hb=1. tag=pairone-545696-hb1
