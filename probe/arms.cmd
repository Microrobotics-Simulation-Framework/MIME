r11bld-19-a	python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_FLAGSHIP.json grid=.025
r11bld-19-b	python run.py scenes.json meet FLAGSHIP .05 out/meet_FLAGSHIP.json grid=.025
r11bld-19-c	python run.py scenes.json meet-off HARD .05 out/meet-off_HARD.json grid=.025 steps=10
r11bld-19-d	python run.py free.json close-box HARD .05 out/close-box_HARD.json grid=.025 ; python run.py free.json close-flat HARD .05 out/close-flat_HARD.json grid=.025
r11bld-19-e	python run.py scenes.json meet HARD .05 out/meet_HARD.json grid=.025 steps=10
