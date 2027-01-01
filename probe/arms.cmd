r11lay-14-a	mkdir -p out ; python probe.py scenes.json strand HARD .05 out/probe_strand_lawB.json march=10 places=25 law=1 cd=.01 cl=.25
r11lay-14-b	mkdir -p out ; python probe.py scenes.json box-glide HARD .05 out/probe_box-glide_lawB.json march=10 places=25 law=1 cd=.01 cl=.25
r11lay-14-c	mkdir -p out ; python probe.py scenes.json strand HARD .05 out/probe_strand_lawB_plant.json march=10 places=9 law=1 cd=.01 cl=.25 plant=.01
