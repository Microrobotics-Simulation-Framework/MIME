r10bl2-9-a	mkdir -p out ; python probe.py scenes.json strand FLAGSHIP .05 out/probe_strand_F_1.json march=10 level=1  ; python probe.py scenes.json strand HARD .05 out/probe_strand_H_1.json march=10 level=1 slope=0 places=25
r10bl2-9-b	mkdir -p out ; python probe.py scenes.json strand FLAGSHIP .05 out/probe_strand_F_0.5.json march=10 level=0.5 slope=0 span=.5
r10bl2-9-c	mkdir -p out ; python probe.py scenes.json corner FLAGSHIP .05 out/probe_corner_F_1.json march=10 level=1 places=25
