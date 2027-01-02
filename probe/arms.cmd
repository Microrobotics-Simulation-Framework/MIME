r11bld-9-a	python fold.py .05 1 .7
r11bld-9-b	python fold.py .025 1 .7
r11bld-9-c	python fold.py .05 1.41421 1.
r11bld-9-d	python run.py soft_scenes.json glide_soft_G10000_HARD HARD .05 out/glide_soft_G10000_HARD_H_.05.json grid=.025
r11bld-9-e	python run.py mixed.json half-glide HARD .05 out/half-glide_H_.05.json grid=.025 ; python run.py mixed.json half-glide FLAGSHIP .05 out/half-glide_F_.05.json grid=.025
r11bld-9-f	python run.py soft_scenes.json slide_0.008_G10000_HARD HARD .05 out/slide_0.008_G10000_HARD_H_.05.json grid=.025
r11bld-9-g	python run.py soft_scenes.json release_HARD HARD .05 out/release_HARD_H_.05.json grid=.025 steps=20
