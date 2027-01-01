r11alm-3a-a	python alm.py open_scenes.json:strand --point FLAGSHIP --dt 0.025 --what sum,gauge,pass,two,half,lie,cells,twin --every 8 --out out_strand_F_025.json
r11alm-3a-b	python alm.py open_scenes.json:corner --point FLAGSHIP --dt 0.025 --what sum,gauge,pass,two,half,lie,cells,twin --every 8 --skip 2 --out out_corner_F_025.json
r11alm-3a-c	python alm.py open_scenes.json:three --point FLAGSHIP --dt 0.025 --what sum,pass,two,half,lie --every 8 --skip 2 --out out_three_F_025.json
r11alm-3a-d	python alm.py open_scenes.json:disc-glide --point HARD --dt 0.025 --what sum,gauge,pass,two,half,lie,cells,twin --every 8 --out out_disc_H_025.json ; python alm.py open_scenes.json:disc-glide --point FLAGSHIP --dt 0.025 --what sum,gauge,pass,two,half,lie,cells --every 8 --out out_disc_F_025.json
r11alm-3a-e	python alm.py open_scenes.json:box-glide --point FLAGSHIP --dt 0.025 --what sum,gauge,pass,two,half,lie,cells,twin --every 8 --skip 2 --out out_box_F_025.json
