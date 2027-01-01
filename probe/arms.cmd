r11lay-3c-a	mkdir -p out ; python run.py scenes.json strand FLAGSHIP 0.05 out/strand_F_.05_law1_level.5.json law=1 level=.5 ; python run.py scenes.json strand FLAGSHIP 0.05 out/strand_F_.05_law1_cd.01_cl.25.json law=1 cd=.01 cl=.25
r11lay-3c-b	mkdir -p out ; python run.py scenes.json corner FLAGSHIP 0.05 out/corner_F_.05_law1_cd.01_cl.25.json law=1 cd=.01 cl=.25 ; python run.py scenes.json corner FLAGSHIP 0.05 out/corner_F_.05_frozen.json  ; python run.py scenes.json faces FLAGSHIP 0.05 out/faces_F_.05_law1_cd.01_cl.25.json law=1 cd=.01 cl=.25
r11lay-3c-c	mkdir -p out ; python run.py scenes.json corner FLAGSHIP 0.05 out/corner_F_.05_law1_level.5.json law=1 level=.5
r11lay-3c-d	mkdir -p out ; python run.py scenes.json faces FLAGSHIP 0.05 out/faces_F_.05_law1_level.5.json law=1 level=.5
r11lay-3c-e	mkdir -p out ; python run.py scenes.json faces FLAGSHIP 0.05 out/faces_F_.05_frozen.json
