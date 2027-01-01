r11lay-20c-b	mkdir -p out ; python run.py scenes.json faces HARD 0.025 out/faces_H_.025_frozen.json
r11lay-20c-d	mkdir -p out ; python run.py scenes.json disc-glide HARD 0.025 out/disc-glide_H_.025_law1_cd.01_cl.25_level.5.json law=1 cd=.01 cl=.25 level=.5 ; python run.py scenes.json disc-glide FLAGSHIP 0.025 out/disc-glide_F_.025_law1_cd.01_cl.25_level.5.json law=1 cd=.01 cl=.25 level=.5
