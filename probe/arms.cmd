r11alm-6-a	for s in strand disc-glide corner box-glide; do python alm.py open_scenes.json:$s --what twin --out out_twin_$s.json; done ; python alm.py judge.json:D1 --point HARD --what twin --out out_twin_D1_H.json
r11alm-6-b	for s in strand disc-glide corner box-glide; do python alm.py open_scenes.json:$s --point HARD --what twin --out out_twin_${s}_H.json; done
r11alm-6-c	for s in three pair tilt disc-spin; do for p in FLAGSHIP HARD; do python alm.py open_scenes.json:$s --point $p --what twin --out out_twin_${s}_$p.json; done; done
