r10ju3-1-pair-b	mkdir -p out ; python se.py pair FLAGSHIP N=6 dt=.0025 c=.04 tag=pair_FLAGSHIP_b ; true
r10ju3-1-pair-n	mkdir -p out ; python se.py pair FLAGSHIP N=8 dt=.005 tag=pair_FLAGSHIP_n ; true
r10ju3-1-pair-ha	mkdir -p out ; python se.py pair HARD N=6 dt=.005 tag=pair_HARD_a ; true
r10ju3-1-pair-hb	mkdir -p out ; python se.py pair HARD N=6 dt=.0025 c=.04 tag=pair_HARD_b ; true
r10ju3-1-pair-hn	mkdir -p out ; python se.py pair HARD N=8 dt=.005 tag=pair_HARD_n ; true
r10ju3-1-meet-a	mkdir -p out ; python se.py meet FLAGSHIP N=6 dt=.01 c=.1 tag=meet_FLAGSHIP_a ; true
r10ju3-1-meet-b	mkdir -p out ; python se.py meet FLAGSHIP N=6 dt=.005 c=.05 tag=meet_FLAGSHIP_b ; true
r10ju3-1-meet-hb	mkdir -p out ; python se.py meet HARD N=6 dt=.005 c=.05 tag=meet_HARD_b ; true
r10ju3-1-off-a	mkdir -p out ; python se.py meet-off FLAGSHIP N=6 dt=.01 c=.1 tag=meet-off_FLAGSHIP_a ; true
r10ju3-1-off-b	mkdir -p out ; python se.py meet-off FLAGSHIP N=6 dt=.005 c=.05 tag=meet-off_FLAGSHIP_b ; true
r10ju3-1-off-hb	mkdir -p out ; python se.py meet-off HARD N=6 dt=.005 c=.05 tag=meet-off_HARD_b ; true
r10ju3-1-shot	mkdir -p out ; python se.py shot FLAGSHIP N=6 dt=.005 c=.05 scenes=scenes3.json tag=shot_FLAGSHIP_b ; true
r10ju3-1-shotoff	mkdir -p out ; python se.py shot-off FLAGSHIP N=6 dt=.005 c=.05 scenes=scenes3.json tag=shot-off_FLAGSHIP_b ; true
