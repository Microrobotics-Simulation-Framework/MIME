r11alm-3b-f	python alm.py judge.json:D1 --point FLAGSHIP --dt 0.05 --what sum,gauge,pass,two,half,lie,cells,twin --out out_D1_F.json
r11alm-3b-g	python alm.py open_scenes.json:box-spin --point HARD --dt 0.05 --what sum,gauge,pass,two,half,lie,cells,twin --every 8 --out out_boxspin_H.json
r11alm-3b-h	python alm.py open_scenes.json:free-disc --point FLAGSHIP --dt 0.05 --what half,lie --out out_freedisc_F.json ; python alm.py open_scenes.json:free-box --point HARD --dt 0.05 --what half,lie --skip 2 --out out_freebox_H.json
r11alm-3b-i	python alm.py open_scenes.json:meet-off --point FLAGSHIP --dt 0.05 --what half --start 4 --win 2 --skip 2 --n 15 --out out_meetoff_F.json
