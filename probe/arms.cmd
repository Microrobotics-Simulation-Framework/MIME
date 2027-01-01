r11rix-2a-e	mkdir -p out ; python rix.py out/box_H_cl12.json box HARD law=1 wall=1 cd=1 cl=12.5 places=32
r11rix-2a-l	mkdir -p out ; python rix.py out/box_H_fro_8.json box HARD steps=8 ramp=.15 places=32
r11rix-2a-m	mkdir -p out ; python rix.py out/box_H_fro_glide.json box HARD V=1,0,0 places=32 ; python rix.py out/box_H_law_glide.json box HARD V=1,0,0 places=16 law=1 wall=1 cd=.01 cl=.25
