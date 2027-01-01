r10aps-1-a	mkdir -p out ; python run.py scenes.json meet FLAGSHIP .05 out/meet_F_.05_law_00.json rule=law way=0 con=0 steps=14 ; python run.py scenes.json meet FLAGSHIP .05 out/meet_F_.05_law_11.json rule=law way=1 con=1 steps=14
r10aps-1-b	mkdir -p out ; python run.py scenes.json meet FLAGSHIP .05 out/meet_F_.05_mid_11.json rule=mid way=1 con=1 steps=14 ; python run.py scenes.json meet FLAGSHIP .05 out/meet_F_.05_twice_11.json rule=twice way=1 con=1 steps=10
r10aps-1-c	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_law_00.json rule=law way=0 con=0
r10aps-1-d	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_law_10.json rule=law way=1 con=0
r10aps-1-e	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_law_01.json rule=law way=0 con=1
r10aps-1-f	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_law_11.json rule=law way=1 con=1
r10aps-1-g	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_mid_11.json rule=mid way=1 con=1
r10aps-1-h	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_own3_11.json rule=own3 way=1 con=1
r10aps-1-i	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_own3_10.json rule=own3 way=1 con=0
r10aps-1-j	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .025 out/meet-off_F_.025_own3_11.json rule=own3 way=1 con=1 steps=28 alarm=0
r10aps-1-k	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .0125 out/meet-off_F_.0125_own3_11.json rule=own3 way=1 con=1 steps=56 alarm=0
r10aps-1-l	mkdir -p out ; python run.py scenes.json turn FLAGSHIP .05 out/turn_F_.05_own3_11.json rule=own3 way=1 con=1 ; python run.py scenes.json turn FLAGSHIP .025 out/turn_F_.025_own3_11.json rule=own3 way=1 con=1 ; python run.py scenes.json turn FLAGSHIP .05 out/turn_F_.05_page_00.json rule=page way=0 con=0
