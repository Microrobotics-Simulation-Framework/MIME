r11ja-29-a	mkdir -p out ; timeout 2500 python run.py all.json J FLAGSHIP .025 out/J__FLAGSHIP__.025__0__new.json grid=.025 ; timeout 1700 python run.py all.json J FLAGSHIP .05 out/J__FLAGSHIP__.05__0__new.json grid=.025
r11ja-29-b	mkdir -p out ; timeout 3560 python res.py all.json M HARD .05 out/M__HARD__.05__0__new.json 3300
r11ja-29-c	mkdir -p out ; timeout 3560 python res.py all.json M FLAGSHIP .05 out/M__FLAGSHIP__.05__0__new.json 3300
