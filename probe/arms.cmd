r11rad-3b-f	mkdir -p out ; python run.py scenes.json faces HARD 0.025 out/faces_H_.025_rad.json
r11rad-3b-g	mkdir -p out ; python run.py scenes.json strand FLAGSHIP 0.025 out/strand_F_.025_rad.json  ; python run.py scenes.json strand HARD 0.05 out/strand_H_.05_rad.json
r11rad-3b-h	mkdir -p out ; python run.py scenes.json strand HARD 0.025 out/strand_H_.025_rad.json
r11rad-3b-i	mkdir -p out ; python run.py scenes.json three HARD 0.05 out/three_H_.05_rad.json
r11rad-3b-j	mkdir -p out ; python run.py scenes.json three HARD 0.025 out/three_H_.025_rad.json
r11rad-3b-k	mkdir -p out ; python run.py scenes.json pair FLAGSHIP 0.05 out/pair_F_.05_rad.json  ; python run.py scenes.json pair FLAGSHIP 0.025 out/pair_F_.025_rad.json
