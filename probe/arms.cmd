r11ja-25-a	mkdir -p out ; timeout 3560 python res.py all.json M HARD .025 out/M__HARD__.025__0__new.json 3300
r11ja-25-b	mkdir -p out ; timeout 3560 python res.py all.json M FLAGSHIP .025 out/M__FLAGSHIP__.025__0__new.json 3300
r11ja-25-c	mkdir -p out ; timeout 2500 python run.py all.json X FLAGSHIP .025 out/X__FLAGSHIP__.025__0__new.json grid=.025 ; timeout 1700 python run.py all.json X FLAGSHIP .05 out/X__FLAGSHIP__.05__0__new.json grid=.025
