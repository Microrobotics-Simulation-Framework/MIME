r10bl2-3-a	mkdir -p out ; python run.py scenes.json box-glide FLAGSHIP .05 out/box-glide_F_.05_end1.json end=1 ; python run.py scenes.json box-glide FLAGSHIP .025 out/box-glide_F_.025_end1.json end=1 ; python run.py scenes.json box-glide FLAGSHIP .025 out/box-glide_F_.025_passes1.json passes=1
r10bl2-3-b	mkdir -p out ; python run.py scenes.json box-spin FLAGSHIP .05 out/box-spin_F_.05_end1.json end=1 ; python run.py scenes.json box-spin FLAGSHIP .05 out/box-spin_F_.05_passes1.json passes=1 ; python run.py scenes.json disc-glide FLAGSHIP .05 out/disc-glide_F_.05_end1.json end=1
r10bl2-3-c	mkdir -p out ; python run.py scenes.json strand FLAGSHIP .05 out/strand_F_.05_end1.json end=1 ; python run.py scenes.json strand FLAGSHIP .025 out/strand_F_.025_end1.json end=1
r10bl2-3-d	mkdir -p out ; python run.py scenes.json corner FLAGSHIP .05 out/corner_F_.05_end1.json end=1
r10bl2-3-e	mkdir -p out ; python run.py scenes.json faces FLAGSHIP .05 out/faces_F_.05_base.json ; python run.py scenes.json faces FLAGSHIP .025 out/faces_F_.025_base.json
r10bl2-3-f	mkdir -p out ; python run.py scenes.json box-glide FLAGSHIP .05 out/box-glide_F_.05_passes3.json passes=3 ; python run.py scenes.json box-glide FLAGSHIP .0125 out/box-glide_F_.0125_base.json
r10bl2-3-g	mkdir -p out ; python soft.py soft_scenes.json glide_soft_G1000_FLAGSHIP .05 out/soft_glide_soft_G1000_FLAGSHIP_.05_base.json steps=8
r10bl2-3-h	mkdir -p out ; python probe.py scenes.json strand FLAGSHIP .05 out/probe_strand_1.json march=10
