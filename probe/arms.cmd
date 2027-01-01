r10bl1-t1	python batch.py "box-glide box-spin disc-glide disc-spin strand" "FLAGSHIP" ".05 .025" "plain two" .25 --passes 2 --rub
r10bl1-t2	python batch.py "corner tilt three pair" "FLAGSHIP" ".05 .025" "plain" .25 --passes 2 --rub
r10bl1-t3	python batch.py "faces point-face" "FLAGSHIP" ".05 .025" "plain" .25 --passes 2 --rub
r10bl1-t4	python free.py open_scenes.json:meet-off --passes 2 --rub --out out1.json
