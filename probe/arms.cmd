r11ja-33-a	mkdir -p out ; timeout 3560 python res.py all.json M HARD .025 out/M__HARD__.025__0__new.json 3250 state=st_HARD.json
r11ja-33-b	mkdir -p out ; timeout 3560 python res.py all.json M FLAGSHIP .025 out/M__FLAGSHIP__.025__0__new.json 3250 state=st_FLAGSHIP.json
r11ja-33-c	mkdir -p out ; timeout 2500 python run.py all.json hN HARD .025 out/hN__HARD__.025__0__new.json grid=.025 ; timeout 1700 python run.py all.json hN HARD .05 out/hN__HARD__.05__0__new.json grid=.025
r11ja-33-d	mkdir -p out ; timeout 2500 python run.py all.json hE HARD .025 out/hE__HARD__.025__0__new.json grid=.025 ; timeout 1700 python run.py all.json hE HARD .05 out/hE__HARD__.05__0__new.json grid=.025
r11ja-33-e	mkdir -p out ; timeout 2500 python run.py all.json Tx1 HARD .025 out/Tx1__HARD__.025__0__new.json grid=.025
