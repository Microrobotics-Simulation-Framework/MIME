r11bld-3-a	python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05.json grid=.025
r11bld-3-b	python run.py scenes.json pair HARD .05 out/pair_H_.05.json grid=.025
r11bld-3-c	python run.py scenes.json disc-glide HARD .05 out/disc-glide_H_.05.json grid=.025 ; python run.py scenes.json disc-glide FLAGSHIP .05 out/disc-glide_F_.05.json grid=.025
r11bld-3-d	python run.py scenes.json faces HARD .05 out/faces_H_.05.json grid=.025
r11bld-3-e	python run.py scenes.json box-glide HARD .05 out/box-glide_H_.05.json grid=.025
r11bld-3-f	python run.py scenes.json strand HARD .05 out/strand_H_.05.json grid=.025
r11bld-3-g	python run.py scenes.json corner HARD .05 out/corner_H_.05.json grid=.025
r11bld-3-h	python run.py free.json close-flat FLAGSHIP .05 out/close-flat_F_.05.json grid=.025
