r10bl1-dg	sh -c "python march.py open_scenes.json:disc-glide --passes 1 --out out1.json && python march.py open_scenes.json:disc-glide --passes 1 --dt .025 --out out2.json && python march.py open_scenes.json:disc-glide --dt .025 --out out3.json"
r10bl1-bg	sh -c "python march.py open_scenes.json:box-glide --passes 1 --out out1.json && python march.py open_scenes.json:box-glide --passes 1 --dt .025 --out out2.json && python march.py open_scenes.json:box-glide --dt .025 --out out3.json"
r10bl1-bs	sh -c "python march.py open_scenes.json:box-spin --passes 1 --out out1.json && python march.py open_scenes.json:box-spin --passes 1 --dt .025 --out out2.json && python march.py open_scenes.json:box-spin --dt .025 --out out3.json"
r10bl1-st	sh -c "python march.py open_scenes.json:strand --passes 1 --dt .025 --out out1.json && python jump.py open_scenes.json:strand --passes 1 --out out2.json"
r10bl1-co	sh -c "python march.py open_scenes.json:corner --passes 1 --out out1.json && python march.py open_scenes.json:corner --passes 1 --dt .025 --out out2.json"
r10bl1-th	sh -c "python march.py open_scenes.json:three --passes 1 --out out1.json && python march.py open_scenes.json:three --passes 1 --dt .025 --out out2.json"
r10bl1-jf1	python jump.py open_scenes.json:strand --passes 1 --H .125 --n 21 --by .001 --out out.json
r10bl1-jf2	python jump.py open_scenes.json:strand --passes 2 --H .125 --n 21 --by .001 --out out.json
