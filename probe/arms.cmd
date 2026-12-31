r10bl1-pu1	python soft.py open_soft.json:pushed_FLAGSHIP --out out.json
r10bl1-pu2	python soft.py open_soft.json:pushed_FLAGSHIP --dt .025 --out out.json
r10bl1-gl1	python soft.py open_soft.json:glide_soft_G1000_FLAGSHIP --out out.json
r10bl1-gst	python soft.py open_soft.json:glide_soft_G1000_FLAGSHIP --stiff 100000 --T .6 --out out.json
r10bl1-pr1	python soft.py open_soft.json:press_G1000_FLAGSHIP --out out.json
r10bl1-sl4	python soft.py open_soft.json:slide_0.04_G1000_FLAGSHIP --out out.json
r10bl1-sl8	python soft.py open_soft.json:slide_0.008_G10000_FLAGSHIP --out out.json
r10bl1-hdg	python march.py open_scenes.json:disc-glide --point HARD --out out.json
r10bl1-hbg	python march.py open_scenes.json:box-glide --point HARD --out out.json
r10bl1-hpa	python march.py open_scenes.json:pair --point HARD --out out.json
r10bl1-fdg	python march.py open_scenes.json:disc-glide --H .125 --out out.json
r10bl1-fbg	python march.py open_scenes.json:box-glide --H .125 --out out.json
r10bl1-jst	python jump.py open_scenes.json:strand --out out.json
