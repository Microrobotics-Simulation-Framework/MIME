r9ga2-o1	python t6.py F3s 48 8 .5 .05 dgb 100 4,12,8 && python t6.py F3s 48 8 .5 .025 dgb 100 4,12,8
r9ga2-o2	python t6.py F3s 48 8 .5 .0125 dgb 100 4,12,8
r9ga2-o3	TH=1e-3 python t6.py F3s 48 8 .5 .025 dgb 100 4,12,8 && TH=1e-5 python t6.py F3s 48 8 .5 .025 dgb 100 4,12,8
r9ga2-o4	python t6.py F3s 48 8 .25 .025 dgb 100 4,12,4
r9ga2-o5	python t6.py F3s 48 8 .5 .025 fullb 100 4,12,8
r9ga2-o6	python t6.py F3s 48 8 .5 .025 dgb 1000 4,12,8 && python t6.py F3s 48 8 .5 .05 dgb 1000 4,12,8
r9ga2-o7	SCENE=glide python t6.py F3 48 8 .5 .05 dgb 100 4,6,4 && SCENE=glide python t6.py F3 48 8 .5 .025 dgb 100 4,6,4 && SCENE=glide python t6.py F3 48 8 .25 .025 dgb 100 4,6,2
r9ga2-o8	python t6.py F3s 128 12 .5 .0125 dgb 100 4,8,6
