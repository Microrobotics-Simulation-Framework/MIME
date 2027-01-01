r11alm-6b-d	for s in box-spin faces point-face; do for p in FLAGSHIP HARD; do python alm.py open_scenes.json:$s --point $p --what twin --out out_twin_${s}_$p.json; done; done
