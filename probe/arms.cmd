r10bl1-st1	python march.py open_scenes.json:strand  --out out.json
r10bl1-st2	python march.py open_scenes.json:strand --dt .025 --out out.json
r10bl1-th1	python march.py open_scenes.json:three  --out out.json
r10bl1-th2	python march.py open_scenes.json:three --dt .025 --out out.json
r10bl1-pa1	python march.py open_scenes.json:pair  --out out.json
r10bl1-pa2	python march.py open_scenes.json:pair --dt .025 --out out.json
r10bl1-co1	python march.py open_scenes.json:corner  --out out.json
r10bl1-co2	python march.py open_scenes.json:corner --dt .025 --out out.json
r10bl1-fa1	python march.py open_scenes.json:faces  --out out.json
r10bl1-fa2	python march.py open_scenes.json:faces --dt .025 --out out.json
r10bl1-ti1	python march.py open_scenes.json:tilt  --out out.json
r10bl1-pf1	python march.py open_scenes.json:point-face  --out out.json
r10bl1-st1p	python march.py open_scenes.json:strand --passes 1 --out out.json
