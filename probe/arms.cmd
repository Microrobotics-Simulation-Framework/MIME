r11rad-4-a	mkdir -p out ; python run.py open.json meet FLAGSHIP 0.05 out/meet_F_.05_film0.json film=0 ; python run.py open.json meet FLAGSHIP 0.05 out/meet_F_.05_rad.json
r11rad-4-b	mkdir -p out ; python run.py open.json meet HARD 0.05 out/meet_H_.05_rad.json
r11rad-4-c	mkdir -p out ; python run.py open.json free-disc FLAGSHIP 0.05 out/free-disc_F_.05_rad.json  ; python run.py open.json free-box FLAGSHIP 0.05 out/free-box_F_.05_rad.json
r11rad-4-d	mkdir -p out ; python run.py open.json tilt FLAGSHIP 0.05 out/tilt_F_.05_rad.json  ; python run.py open.json point-face FLAGSHIP 0.05 out/point-face_F_.05_rad.json
r11rad-4-e	mkdir -p out ; python run.py open.json box-glide FLAGSHIP 0.05 out/box-glide_F_.05_rad.json  ; python run.py open.json box-glide HARD 0.05 out/box-glide_H_.05_rad.json  ; python run.py open.json disc-spin HARD 0.05 out/disc-spin_H_.05_rad.json
