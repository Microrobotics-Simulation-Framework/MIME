r11bld-12-a	python run.py scenes.json meet-off HARD .05 out/meet-off_H_.05.json grid=.025 steps=11
r11bld-12-b	python run.py scenes.json meet HARD .05 out/meet_H_.05.json grid=.025 steps=12
r11bld-12-c	python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05.json grid=.025
r11bld-12-d	python run.py scenes.json meet FLAGSHIP .05 out/meet_F_.05.json grid=.025
r11bld-12-e	python run.py scenes.json free-box HARD .05 out/free-box_H_.05.json grid=.025 ; python run.py scenes.json free-box FLAGSHIP .05 out/free-box_F_.05.json grid=.025
r11bld-12-f	python run.py scenes.json free-disc HARD .05 out/free-disc_H_.05.json grid=.025 ; python run.py scenes.json free-disc FLAGSHIP .05 out/free-disc_F_.05.json grid=.025
r11bld-12-g	python run.py free.json close-round HARD .05 out/close-round_H_.05.json grid=.025 ; python run.py free.json close-rbox HARD .05 out/close-rbox_H_.05.json grid=.025
r11bld-12-h	python run.py scenes.json pair FLAGSHIP .05 out/pair_F_.05.json grid=.025 ; python run.py scenes.json faces FLAGSHIP .05 out/faces_F_.05.json grid=.025
r11bld-12-i	python run.py scenes.json corner FLAGSHIP .05 out/corner_F_.05.json grid=.025 ; python run.py scenes.json box-glide FLAGSHIP .05 out/box-glide_F_.05.json grid=.025
