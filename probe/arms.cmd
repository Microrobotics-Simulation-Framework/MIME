r10bl2-22-a	mkdir -p out ; python run.py scenes.json pair HARD 0.05 out/pair_H_.05_level0.5_passes2.json level=0.5 passes=2
r10bl2-22-b	mkdir -p out ; python run.py scenes.json pair HARD 0.05 out/pair_H_.05_level0.5_passes2_end1.json level=0.5 passes=2 end=1
r10bl2-22-c	mkdir -p out ; python run.py soft_scenes.json glide_soft_G10000_HARD HARD .05 out/glide_hard_.05.json
