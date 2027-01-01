r11alm-0-a	python alm.py open_scenes.json:strand --point HARD --what sum,gauge,two,half,lie,same,cells,rich --n 5 --out out_strand_H.json
r11alm-0-b	python alm.py open_scenes.json:pair --point HARD --fault one --what sum,pass,half,lie --n 8 --out out_pair_one.json
r11alm-0-c	python alm.py open_soft.json:glide_soft_G1000_FLAGSHIP --what half --n 4 --out out_soft.json && python alm.py open_scenes.json:meet-off --what half,lie --start 4 --n 7 --out out_meetoff.json
