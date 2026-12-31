r10bl1-fd	sh -c "python free.py open_scenes.json:free-disc --out out1.json && python free.py open_scenes.json:free-disc --point HARD --out out2.json"
r10bl1-fb	sh -c "python free.py open_scenes.json:free-box --out out1.json && python free.py open_scenes.json:free-box --point HARD --out out2.json"
r10bl1-me	python free.py open_scenes.json:meet --out out1.json
r10bl1-meh	python free.py open_scenes.json:meet --point HARD --out out1.json
r10bl1-mo	python free.py open_scenes.json:meet-off --out out1.json
r10bl1-moh	python free.py open_scenes.json:meet-off --point HARD --out out1.json
r10bl1-hbf	python march.py open_scenes.json:box-glide --point HARD --H .125 --out out1.json
