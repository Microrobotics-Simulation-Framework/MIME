r11bld-10-a	python run.py soft_more.json glide_round_G1000_FLAGSHIP FLAGSHIP .05 out/glide_round_G1000_FLAGSHIP_F_.05.json grid=.025
r11bld-10-b	python run.py soft_more.json glide_round_G10000_HARD HARD .05 out/glide_round_G10000_HARD_H_.05.json grid=.025
r11bld-10-c	python run.py scenes.json three HARD .05 out/three_H_.05.json grid=.025
r11bld-10-d	python run.py scenes.json three REST .05 out/three_R_.05.json grid=.025 steps=20 ; python run.py scenes.json box-tour REST .05 out/box-tour_R_.05.json grid=.025 ; python run.py scenes.json box-tour HARD .05 out/box-tour_H_.05.json grid=.025
