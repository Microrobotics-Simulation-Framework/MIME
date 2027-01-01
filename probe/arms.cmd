r11rix-12a-a	mkdir -p out ; python rix.py out/box_H_p5.json box HARD passes=5 places=32 ; python rix.py out/box_H_p3.json box HARD passes=3 places=32
r11rix-12a-b	mkdir -p out ; python rix.py out/box_H_law_p5_0.json box HARD law=1 wall=1 cd=.01 cl=.25 passes=5 places=32 part=0/2
r11rix-12a-c	mkdir -p out ; python rix.py out/box_H_law_p5_1.json box HARD law=1 wall=1 cd=.01 cl=.25 passes=5 places=32 part=1/2
