r10bl2-17-a	mkdir -p out ; python probe.py scenes.json strand FLAGSHIP .05 out/jump_strand_F_1.json march=10 level=1  ; python probe.py scenes.json strand FLAGSHIP .05 out/jump_strand_F_1_planted.json march=10 level=1 slope=0 next=2 plant=.01
r10bl2-17-b	mkdir -p out ; python probe.py scenes.json strand FLAGSHIP .05 out/jump_strand_F_0.5.json march=10 level=0.5 slope=0 span=.5
