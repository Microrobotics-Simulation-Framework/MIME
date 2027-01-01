r11rad-9-a	mkdir -p out ; python run11.py meet-off HARD .05 out/meet-off_H_.05.json who=rad prog=rad limit=55
r11rad-9-b	mkdir -p out ; python touch.py HARD 7.5e-7 .00625 plain 3 > out/touch.txt ; python run11.py meet-off FLAGSHIP .05 out/meet-off_F_.05.json who=rad prog=rad steps=10
