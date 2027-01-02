r11cmb-3-a	python run.py free.json close-round HARD .05 out/wall_2cut.json grid=.025 limit=12 places=2 ; python run.py free.json close-round HARD .05 out/wall_4cut.json grid=.025 limit=17 places=4 ; python run.py free.json close-round HARD .025 out/wall_4cut025.json grid=.025 limit=24 places=4
r11cmb-3-b	python run.py scenes.json strand HARD .05 out/strand64_4.json grid=.025 steps=22 limit=45 places=4
r11cmb-3-c	python run.py soft_scenes.json pushed_HARD HARD .05 out/pushH_4.json grid=.025 limit=50 places=4
