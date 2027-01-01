r11rix-1-a	mkdir -p out ; python rix.py out/box_H_fro.json box HARD ; python rix.py out/box_F_fro.json box FLAGSHIP
r11rix-1-b	mkdir -p out ; python rix.py out/box_H_half.json box HARD level=.5 places=32
r11rix-1-c	mkdir -p out ; python rix.py out/box_F_half.json box FLAGSHIP level=.5 places=32
r11rix-1-d	mkdir -p out ; python rix.py out/box_H_law0.json box HARD law=1 wall=1 cd=.01 cl=.25 places=48 part=0/2
r11rix-1-e	mkdir -p out ; python rix.py out/box_H_law1.json box HARD law=1 wall=1 cd=.01 cl=.25 places=48 part=1/2
r11rix-1-f	mkdir -p out ; python rix.py out/box_F_law0.json box FLAGSHIP law=1 wall=1 cd=.01 cl=.25 places=48 part=0/2
r11rix-1-g	mkdir -p out ; python rix.py out/box_F_law1.json box FLAGSHIP law=1 wall=1 cd=.01 cl=.25 places=48 part=1/2
r11rix-1-h	mkdir -p out ; python rix.py out/box_H_law_1.33.json box HARD law=1 wall=1 cd=.01 cl=.25 places=48 level=1.3333333333333333
r11rix-1-i	mkdir -p out ; python rix.py out/disc_H_turn.json disc HARD slide=turn places=16 ; python rix.py out/disc_H_turn_law.json disc HARD slide=turn places=16 law=1 wall=1 cd=.01 cl=.25 ; python rix.py out/disc_F_turn.json disc FLAGSHIP slide=turn places=16
r11rix-1-j	mkdir -p out ; python rix.py out/discs_H_turn.json discs HARD slide=turn places=16 ; python rix.py out/discs_F_turn.json discs FLAGSHIP slide=turn places=16
r11rix-1-k	mkdir -p out ; python rix.py out/disc_H_fro.json disc HARD places=48 ; python rix.py out/disc_F_fro.json disc FLAGSHIP places=32
