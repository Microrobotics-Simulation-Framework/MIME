spin	python spin.py 0 1 .1 3 .05 .25 .2 out.json
slow	python slow.py out.json .25 corner:45
layer	python layer.py box 100 100 1 1000 100 .6 .05 .25 .15 out.json
disc	python layer.py disc 100 100 1 1000 100 .6 .05 .25 .15 out.json
