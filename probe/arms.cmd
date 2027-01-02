r11cmb-2-a	python run.py scenes.json strand HARD .05 out/strand_2.json grid=.025 sides=128 steps=22 limit=45 places=2
r11cmb-2-b	python run.py scenes.json strand HARD .05 out/strand_4.json grid=.025 sides=128 steps=22 limit=45 places=4
r11cmb-2-c	python run.py scenes.json strand HARD .05 out/strand_4plant.json grid=.025 sides=128 steps=22 limit=45 places=4 plant=1
r11cmb-2-d	python run.py scenes.json meet-off FLAGSHIP .05 out/meet_2cut.json grid=.025 limit=42 places=2
r11cmb-2-e	python run.py scenes.json meet-off FLAGSHIP .05 out/meet_4cut.json grid=.025 limit=42 places=4
r11cmb-2-f	python run.py scenes.json meet-off FLAGSHIP .05 out/meet_4nocut.json grid=.025 limit=42 places=4 cut=0
r11cmb-2-g	python run.py scenes.json meet-off FLAGSHIP .05 out/meet_2nocut.json grid=.025 limit=42 places=2 cut=0
r11cmb-2-h	python run.py scenes.json meet-off FLAGSHIP .05 out/meet_4cutnomean.json grid=.025 limit=42 places=4 mean=0
r11cmb-2-i	python run.py cat.json box-disc FLAGSHIP .05 out/box_2cut.json grid=.025 limit=42 places=2
r11cmb-2-j	python run.py cat.json box-disc FLAGSHIP .05 out/box_4cut.json grid=.025 limit=42 places=4
r11cmb-2-k	python run.py cat.json box-disc FLAGSHIP .025 out/box_4cut025.json grid=.025 limit=42 places=4
r11cmb-2-l	python run.py soft_scenes.json pushed_FLAGSHIP FLAGSHIP .05 out/push_4.json grid=.025 limit=25 places=4 ; python run.py soft_scenes.json pushed_FLAGSHIP FLAGSHIP .05 out/push_2.json grid=.025 limit=25 places=2
