r10bl2-23-a	mkdir -p out ; python run.py scenes.json meet FLAGSHIP 0.05 out/meet_F_.05_one.json  ; python run.py scenes.json free-disc FLAGSHIP 0.05 out/free-disc_F_.05_one.json  ; python run.py scenes.json free-disc FLAGSHIP 0.025 out/free-disc_F_.025_one.json
r10bl2-23-b	mkdir -p out ; python run.py scenes.json meet FLAGSHIP 0.025 out/meet_F_.025_one.json
r10bl2-23-c	mkdir -p out ; python run.py scenes.json free-box FLAGSHIP 0.05 out/free-box_F_.05_one.json  ; python run.py scenes.json free-box FLAGSHIP 0.025 out/free-box_F_.025_one.json
r10bl2-23-d	mkdir -p out ; python run.py scenes.json free-box HARD 0.05 out/free-box_H_.05_one.json  ; python run.py scenes.json free-disc HARD 0.05 out/free-disc_H_.05_one.json  ; python run.py scenes.json free-disc HARD 0.025 out/free-disc_H_.025_one.json
r10bl2-23-e	mkdir -p out ; python run.py scenes.json meet HARD 0.05 out/meet_H_.05_one.json
r10bl2-23-f	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP 0.05 out/meet-off_F_.05_one.json
r10bl2-23-g	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP 0.025 out/meet-off_F_.025_one.json
r10bl2-23-h	mkdir -p out ; python run.py scenes.json meet-off HARD 0.05 out/meet-off_H_.05_one.json
r10bl2-23-i	mkdir -p out ; python run.py scenes.json free-disc FLAGSHIP 0.05 out/free-disc_F_.05_tie0.json tie=0 ; python run.py scenes.json meet FLAGSHIP 0.05 out/meet_F_.05_tie0_steps8.json tie=0 steps=8
