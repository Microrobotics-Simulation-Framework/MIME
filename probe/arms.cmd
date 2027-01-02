r11ja-37-a	mkdir -p out ; timeout 3560 python run.py all.json T HARD .025 out/T__HARD__.025__0__nm.json grid=.025
r11ja-37-b	mkdir -p out ; timeout 3560 python run.py all.json R HARD .025 out/R__HARD__.025__0__nm.json grid=.025 ; timeout 900 python run.py all.json R HARD .05 out/R__HARD__.05__0__nm.json grid=.025
