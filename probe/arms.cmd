r11cmb-5-a	python run.py scenes.json meet-off FLAGSHIP .05 out/meet_4never.json grid=.025 limit=52 places=4 cut=0
r11cmb-5-b	python run.py scenes.json meet-off FLAGSHIP .05 out/meet_2cut.json grid=.025 limit=50 places=2 resume=meet_2cut.state
r11cmb-5-c	python run.py scenes.json meet-off FLAGSHIP .05 out/meet_4cut.json grid=.025 limit=50 places=4 resume=meet_4cut.state
r11cmb-5-d	python run.py cat.json box-disc FLAGSHIP .05 out/box_4cut.json grid=.025 limit=50 places=4 resume=box_4cut.state
r11cmb-5-e	python run.py cat.json box-disc FLAGSHIP .025 out/box_4cut025.json grid=.025 limit=52 places=4 resume=box_4cut025.state
