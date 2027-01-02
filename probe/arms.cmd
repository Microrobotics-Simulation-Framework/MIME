r11ja-39-a	mkdir -p out ; timeout 3560 python run.py all.json M FLAGSHIP .05 out/M__FLAGSHIP__.05__0__co.json level=1.41421 grid=.025
r11ja-39-b	mkdir -p out ; timeout 3400 python run.py all.json W HARD .05 out/W__HARD__.05__0__new_L1.json level=1
r11ja-39-c	mkdir -p out ; timeout 3400 python run.py all.json W HARD .05 out/W__HARD__.05__0__new_L.5.json level=.5
