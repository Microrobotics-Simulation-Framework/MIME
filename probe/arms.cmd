r11rac-1-a	mkdir -p out ; python run11.py strand FLAGSHIP .05 out/s.json ; python run11.py corner HARD .05 out/c.json ; python run11.py three FLAGSHIP .05 out/t.json steps=6 ; python run11.py faces FLAGSHIP .05 out/f.json steps=4
r11rac-1-b	mkdir -p out ; python run11.py glide_soft_G10000_FLAGSHIP FLAGSHIP .05 out/g.json ; python run11.py pushed_HARD HARD .05 out/h.json
r11rac-1-c	mkdir -p out ; python run11.py meet-off FLAGSHIP .05 out/m.json
