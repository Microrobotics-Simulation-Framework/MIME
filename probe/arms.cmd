r10bl1-w1	python batch.py "box-tour" "FLAGSHIP HARD" ".05" "plain" .25 --passes 2
r10bl1-w2	python batch.py "box-tour" "FLAGSHIP HARD" ".05" "plain" .25 --passes 2 --rub
r10bl1-w3	python soft.py open_soft.json:glide_soft_G1000_FLAGSHIP --passes 2 --rub --out out.json --keep state.npz
