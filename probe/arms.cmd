r10bl2-20-a	mkdir -p out ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_level0.5.json level=0.5 ; python run.py scenes.json corner HARD 0.05 out/corner_H_.05_level0.5.json level=0.5
r10bl2-20-b	mkdir -p out ; python run.py scenes.json pair HARD 0.05 out/pair_H_.05_level0.5.json level=0.5
r10bl2-20-c	mkdir -p out ; python run.py scenes.json disc-glide HARD 0.05 out/disc-glide_H_.05_level0.5.json level=0.5 ; python run.py scenes.json strand HARD 0.05 out/strand_H_.05_level0.5.json level=0.5
