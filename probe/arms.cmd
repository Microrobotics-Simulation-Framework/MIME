r11rix-12b-a	mkdir -p out ; python rix.py out/box_F_p5.json box FLAGSHIP passes=5 places=32 ; python rix.py out/box_F_p1.json box FLAGSHIP passes=1 places=32
r11rix-12b-c	mkdir -p out ; python rix.py out/box_F_coat_p5.json box FLAGSHIP law=1 cd=.01 cl=.25 passes=5 places=32
r11rix-12b-e	mkdir -p out ; python rix.py out/box_F_coat_m32.json box FLAGSHIP law=1 cd=.01 cl=.25 m=32 places=32
