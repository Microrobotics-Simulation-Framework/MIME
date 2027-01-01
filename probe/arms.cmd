r10bl2-25-c	mkdir -p out ; python probe.py scenes.json strand HARD .05 out/jump_strand_H_1.json march=10 level=1 slope=0 ; python probe.py scenes.json box-glide HARD .05 out/jump_box-glide_H_1.json march=10 level=1 span=.1 places=21
r10bl2-25-d	mkdir -p out ; python probe.py scenes.json corner FLAGSHIP .05 out/jump_corner_F_1.json march=10 level=1 span=.02 places=25
r10bl2-25-e	mkdir -p out ; python probe.py scenes.json corner FLAGSHIP .05 out/jump_corner_F_0.5.json march=10 level=0.5 slope=0 span=.04 places=21 next=2
r10bl2-25-f	mkdir -p out ; python probe.py scenes.json three FLAGSHIP .05 out/jump_three_F_1.json march=10 level=1 slope=0 span=.02 places=21
