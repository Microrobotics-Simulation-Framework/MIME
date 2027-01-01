r11rix-12c-b	mkdir -p out ; python rix.py out/box_H_coat_p5.json box HARD law=1 cd=.01 cl=.25 passes=5 places=32
r11rix-12c-d	mkdir -p out ; python rix.py out/box_H_coat_m32.json box HARD law=1 cd=.01 cl=.25 m=32 places=32
r11rix-12c-f	mkdir -p out ; python rix.py out/box_H_coat_g.016.json box HARD law=1 cd=.01 cl=.25 gap=.016 places=24 ; python rix.py out/box_F_coat_g.016.json box FLAGSHIP law=1 cd=.01 cl=.25 gap=.016 places=24
