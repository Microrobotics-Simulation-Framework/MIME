c1	for s in sideblock-545696 cornerblock-545696; do python -W ignore frun.py $s; done
c2	for s in floorsheet-545696 cornersheet-545696; do python -W ignore frun.py $s; done
c3	for s in midsheet-545696 rigidfloor-545696; do python -W ignore frun.py $s; done
c4	python -W ignore frun.py pairone-545696
c5	python -W ignore frun.py ghosttilt-545696
c6	for s in floorblock-853973 cornerblock-853973; do python -W ignore frun.py $s; done
c7	python -W ignore frun.py pair-853973
c8	python -W ignore frun.py blocksheet-534745
c9	python -W ignore frun.py wallpair-545697
c10	python -W ignore frun.py ghosttilt-853973
