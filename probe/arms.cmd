r11rix-9-a	mkdir -p out ; python rix.py out/box_H_cl1_m32_0.json box HARD law=1 wall=1 cd=1 cl=1 m=24 mw=24 places=32 part=0/2
r11rix-9-b	mkdir -p out ; python rix.py out/box_H_cl1_m32_1.json box HARD law=1 wall=1 cd=1 cl=1 m=24 mw=24 places=32 part=1/2
r11rix-9-c	mkdir -p out ; python rix.py out/disc_H_turn_n96.json disc HARD slide=turn places=16 law=1 wall=1 cd=.01 cl=.25 n=96 ; python rix.py out/disc_H_turn_n64.json disc HARD slide=turn places=16 law=1 wall=1 cd=.01 cl=.25 n=64
r11rix-9-d	mkdir -p out ; python rix.py out/disc_H_law.json disc HARD places=32 law=1 wall=1 cd=.01 cl=.25
