r11lay-8-a	mkdir -p out ; python run.py scenes.json disc-spin HARD 0.05 out/disc-spin_H_.05_law1_level.5_steps8.json law=1 level=.5 steps=8
r11lay-8-b	mkdir -p out ; python run.py scenes.json corner HARD 0.05 out/corner_H_.05_law1_cd.0006.json law=1 cd=.0006 ; python run.py scenes.json faces HARD 0.05 out/faces_H_.05_law1_cd.0006.json law=1 cd=.0006
r11lay-8-c	mkdir -p out ; python run.py scenes.json corner FLAGSHIP 0.05 out/corner_F_.05_law1_cd.0006.json law=1 cd=.0006 ; python run.py scenes.json faces FLAGSHIP 0.05 out/faces_F_.05_law1_cd.0006.json law=1 cd=.0006
r11lay-8-d	mkdir -p out ; python run.py scenes.json box-spin FLAGSHIP 0.05 out/box-spin_F_.05_law1_level.5.json law=1 level=.5
