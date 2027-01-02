r11ja-40-a	mkdir -p out ; timeout 3400 python run.py all.json W FLAGSHIP .05 out/W__FLAGSHIP__.05__0__new_L1.json level=1
r11ja-40-b	mkdir -p out ; timeout 3400 python run.py all.json W FLAGSHIP .05 out/W__FLAGSHIP__.05__0__new_L.5.json level=.5
r11ja-40-c	mkdir -p out ; timeout 2500 python run.py all.json Gx1 HARD .025 out/Gx1__HARD__.025__0__new.json grid=.025
