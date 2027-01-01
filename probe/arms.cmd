r11lay-7a-a	mkdir -p out ; python run.py scenes.json box-tour HARD 0.05 out/box-tour_H_.05_law1_H.125.json law=1 H=.125 ; python run.py scenes.json tilt HARD 0.05 out/tilt_H_.05_law1_wall1_H.125.json law=1 wall=1 H=.125
r11lay-7a-b	mkdir -p out ; python run.py scenes.json box-tour HARD 0.05 out/box-tour_H_.05_law1_m32_k32_na6.json law=1 m=32 k=32 na=6
r11lay-7a-c	mkdir -p out ; python run.py scenes.json box-tour HARD 0.05 out/box-tour_H_.05_law1_level.35.json law=1 level=.35
r11lay-7a-d	mkdir -p out ; python run.py scenes.json box-tour HARD 0.025 out/box-tour_H_.025_law1_level.5.json law=1 level=.5
r11lay-7a-e	mkdir -p out ; python run.py scenes.json box-tour HARD 0.025 out/box-tour_H_.025_law1.json law=1 ; python run.py scenes.json box-tour HARD 0.05 out/box-tour_H_.05_law1_end1.json law=1 end=1 ; python run.py scenes.json box-tour HARD 0.05 out/box-tour_H_.05_law1_cl.25.json law=1 cl=.25
