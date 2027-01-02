r11bld-17-a	python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_FLAGSHIP.json grid=.025
r11bld-17-b	python run.py scenes.json meet FLAGSHIP .05 out/meet_FLAGSHIP.json grid=.025
r11bld-17-c	python run.py scenes.json meet-off HARD .05 out/meet-off_HARD.json grid=.025 steps=10
r11bld-17-d	python run.py scenes.json meet HARD .05 out/meet_HARD.json grid=.025 steps=10
r11bld-17-e	python run.py free.json close-box HARD .05 out/close-box_HARD.json grid=.025 ; python run.py free.json close-flat HARD .05 out/close-flat_HARD.json grid=.025
r11bld-17-f	python run.py free.json close-round HARD .05 out/close-round_HARD.json grid=.025 ; python run.py free.json close-rbox HARD .05 out/close-rbox_HARD.json grid=.025
r11bld-17-g	python run.py free.json close-flat FLAGSHIP .05 out/close-flat_FLAGSHIP.json grid=.025 ; python run.py free.json close-box FLAGSHIP .05 out/close-box_FLAGSHIP.json grid=.025
