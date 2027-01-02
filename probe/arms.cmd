r11sk2-17a	python slide.py bullet HARD .25 0 2 out.json --plant 620417
r11sk2-17b	python slide.py bullet HARD .25 1 2 out.json --plant 620417
r11sk2-17c	python slide.py bullet HARD .25 0 2 out.json --plant 871350 --plain
r11sk2-17d	python slide.py bullet HARD .25 1 2 out.json --plant 871350 --plain
r11sk2-17e	python march.py bullet.json:bullet-glide --point HARD --dt .05 --out out_bullet-glide_law.json && python march.py bullet.json:bullet-wall --point HARD --dt .05 --out out_bullet-wall_law.json
r11sk2-17f	python march.py bullet.json:bullet-glide --point HARD --dt .05 --plain --out out_bullet-glide_plain.json && python march.py bullet.json:bullet-wall --point HARD --dt .05 --plain --out out_bullet-wall_plain.json
