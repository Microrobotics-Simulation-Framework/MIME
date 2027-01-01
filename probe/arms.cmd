r11rix-6c-e	mkdir -p out ; python rix.py out/boxes_F_x_law_0.json boxes FLAGSHIP span=.5 places=32 law=1 wall=1 cd=.01 cl=.25 part=0/2
r11rix-6c-f	mkdir -p out ; python rix.py out/boxes_F_x_law_1.json boxes FLAGSHIP span=.5 places=32 law=1 wall=1 cd=.01 cl=.25 part=1/2
r11rix-6c-j	mkdir -p out ; python rix.py out/box_H_y.json box HARD slide=y span=.04 from=-.01 places=32 ; python rix.py out/box_F_y.json box FLAGSHIP slide=y span=.04 from=-.01 places=32 ; python rix.py out/box_F_y_law.json box FLAGSHIP slide=y span=.04 from=-.01 places=10 law=1 wall=1 cd=.01 cl=.25
