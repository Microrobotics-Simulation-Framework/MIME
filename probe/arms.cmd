r10aps-9-a	mkdir -p out ; python run.py scenes.json pair FLAGSHIP .05 out/pair_F_.05_own3_03.json rule=own3 way=0 con=3 alarm=0 ; python run.py scenes.json strand FLAGSHIP .05 out/strand_F_.05_own3_03.json rule=own3 way=0 con=3 alarm=0
r10aps-9-b	mkdir -p out ; python run.py scenes.json faces FLAGSHIP .05 out/faces_F_.05_own3_03.json rule=own3 way=0 con=3 alarm=0
r10aps-9-c	mkdir -p out ; python run.py scenes.json corner FLAGSHIP .05 out/corner_F_.05_own3_03.json rule=own3 way=0 con=3 alarm=0 ; python run.py scenes.json tri FLAGSHIP .05 out/tri_F_.05_own3_13.json rule=own3 way=1 con=3 alarm=0
