r11rix-6a-a	mkdir -p out ; python rix.py out/boxes_H_x.json boxes HARD span=.5 places=32
r11rix-6a-b	mkdir -p out ; python rix.py out/boxes_F_x.json boxes FLAGSHIP span=.5 places=32
r11rix-6a-g	mkdir -p out ; python rix.py out/boxes_H_both.json boxes HARD slide=both places=16 ; python rix.py out/boxes_F_both.json boxes FLAGSHIP slide=both places=16
