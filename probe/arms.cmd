r11alm-1-a	python alm.py open_scenes.json:strand --point FLAGSHIP --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_strand_F.json
r11alm-1-b	python alm.py open_scenes.json:strand --point HARD --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_strand_H.json
r11alm-1-c	python alm.py open_scenes.json:three --point FLAGSHIP --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_three_F.json
r11alm-1-d	python alm.py open_scenes.json:corner --point FLAGSHIP --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_corner_F.json
r11alm-1-e	python alm.py open_scenes.json:pair --point FLAGSHIP --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_pair_F.json && python alm.py open_scenes.json:disc-glide --point FLAGSHIP --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_disc-glide_F.json
r11alm-1-f	python alm.py open_scenes.json:pair --point HARD --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_pair_H.json
r11alm-1-g	python alm.py open_scenes.json:disc-glide --point HARD --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_disc-glide_H.json && python alm.py open_scenes.json:disc-spin --point HARD --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_disc-spin_H.json
r11alm-1-h	python alm.py open_scenes.json:box-glide --point FLAGSHIP --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_box-glide_F.json
r11alm-1-i	python alm.py open_scenes.json:box-glide --point HARD --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_box-glide_H.json
r11alm-1-j	python alm.py judge.json:D1 --point HARD --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_D1_H.json
r11alm-1-k	python alm.py open_scenes.json:point-face --point FLAGSHIP --what sum,gauge,pass,two,half,lie,cells --every 4 --skip 2 --out out_point-face_F.json
r11alm-1-l	python alm.py open_scenes.json:tilt --point FLAGSHIP --what sum,gauge,pass,two,half,lie,cells --every 4 --out out_tilt_F.json
