r11cmb-6-a	python run.py scenes.json strand HARD .05 out/w_strand64_2.json grid=.025 steps=22 limit=45 places=2 num.weakM=0
r11cmb-6-b	python run.py scenes.json strand HARD .05 out/w_strand128_4.json grid=.025 sides=128 steps=22 limit=52 places=4 num.weakM=0
r11cmb-6-c	python run.py scenes.json strand HARD .025 out/w_strand64_2h.json grid=.025 steps=44 limit=52 places=2 num.weakM=0
r11cmb-6-d	python run.py scenes.json strand HARD .05 out/w_strand128_2.json grid=.025 sides=128 steps=22 limit=45 places=2 num.weakM=0
r11cmb-6-e	python run.py scenes.json disc-glide HARD .05 out/w_disc-glide_H.json grid=.025 limit=12 num.weakM=0 ; python run.py scenes.json pair HARD .05 out/w_pair_H.json grid=.025 limit=20 num.weakM=0 ; python run.py scenes.json box-glide HARD .05 out/w_box-glide_H.json grid=.025 limit=18 num.weakM=0
r11cmb-6-f	python run.py scenes.json strand FLAGSHIP .05 out/w_strand_F.json grid=.025 steps=22 limit=28 num.weakM=0 ; python run.py scenes.json box-glide FLAGSHIP .05 out/w_box-glide_F.json grid=.025 limit=12 num.weakM=0
