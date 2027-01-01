r11lay-1-a	mkdir -p out ; python run.py scenes.json box-glide HARD 0.025 out/box-glide_H_.025_frozen.json  ; python run.py scenes.json box-glide HARD 0.025 out/box-glide_H_.025_law1.json law=1
r11lay-1-b	mkdir -p out ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_level.5.json level=.5
r11lay-1-c	mkdir -p out ; python run.py scenes.json box-glide HARD 0.025 out/box-glide_H_.025_level.5.json level=.5
r11lay-1-d	mkdir -p out ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_law1_level.5.json law=1 level=.5
r11lay-1-e	mkdir -p out ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_law1_m10.json law=1 m=10 ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_law1_m4.json law=1 m=4 ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_law1_m24.json law=1 m=24
r11lay-1-f	mkdir -p out ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_law1_k8.json law=1 k=8 ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_law1_na6.json law=1 na=6 ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_law1_k32.json law=1 k=32
r11lay-1-g	mkdir -p out ; python run.py scenes.json box-glide FLAGSHIP 0.05 out/box-glide_F_.05_law1.json law=1 ; python run.py scenes.json box-glide FLAGSHIP 0.025 out/box-glide_F_.025_law1.json law=1
r11lay-1-h	mkdir -p out ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_law1_wall1.json law=1 wall=1 ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_law1_two1.json law=1 two=1
r11lay-1-i	mkdir -p out ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_law1_cl.25.json law=1 cl=.25 ; python run.py scenes.json box-glide HARD 0.05 out/box-glide_H_.05_law1_cl1.json law=1 cl=1
