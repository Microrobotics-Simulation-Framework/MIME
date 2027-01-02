r11bld-5-a	python run.py mixed.json half-glide HARD .05 out/half-glide_H_.05.json grid=.025 ; python run.py mixed.json half-glide FLAGSHIP .05 out/half-glide_F_.05.json grid=.025
r11bld-5-b	python run.py scenes.json free-disc HARD .05 out/free-disc_H_.05.json grid=.025 ; python run.py scenes.json free-disc FLAGSHIP .05 out/free-disc_F_.05.json grid=.025
r11bld-5-c	python run.py scenes.json free-box HARD .05 out/free-box_H_.05.json grid=.025 ; python run.py scenes.json free-box FLAGSHIP .05 out/free-box_F_.05.json grid=.025
r11bld-5-d	python run.py scenes.json meet-off HARD .05 out/meet-off_H_.05.json grid=.025
r11bld-5-e	python run.py jump.json stop-in HARD .05 out/stop-in_H_.05.json grid=.025 ; python run.py jump.json go-on HARD .05 out/go-on_H_.05.json grid=.025 ; python run.py jump.json stop-in FLAGSHIP .05 out/stop-in_F_.05.json grid=.025
r11bld-5-f	python run.py soft_scenes.json pushed_FLAGSHIP FLAGSHIP .05 out/pushed_FLAGSHIP_F_.05.json grid=.025
r11bld-5-g	python run.py soft_scenes.json pushed_HARD HARD .05 out/pushed_HARD_H_.05.json grid=.025
r11bld-5-h	python run.py soft_scenes.json glide_soft_G1000_FLAGSHIP FLAGSHIP .05 out/glide_soft_G1000_FLAGSHIP_F_.05.json grid=.025
r11bld-5-i	python run.py scenes.json disc-glide HARD .025 out/disc-glide_H_.025.json grid=.025 ; python run.py scenes.json disc-glide FLAGSHIP .025 out/disc-glide_F_.025.json grid=.025
r11bld-5-j	python run.py scenes.json pair HARD .025 out/pair_H_.025.json grid=.025
r11bld-5-k	python run.py scenes.json box-glide HARD .025 out/box-glide_H_.025.json grid=.025
