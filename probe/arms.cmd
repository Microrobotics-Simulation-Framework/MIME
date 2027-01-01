bboxf05	python layer.py box 100 100 1 1000 1000 .6 0.1 0.25 0.5 o_1.json w=4 ; python layer.py box 100 100 1 1000 1000 .6 0.05 0.25 0.5 o_05.json w=4
bboxf025	python layer.py box 100 100 1 1000 1000 .6 0.025 0.25 0.5 o_025.json w=4
bboxffine	python layer.py box 100 100 1 1000 1000 .6 0.05 0.125 0.25 o_05fine.json w=4
bboxh05	python layer.py box 1000 1000 1 10000 10000 .6 0.05 0.25 0.5 o_05.json w=4
bboxh025	python layer.py box 1000 1000 1 10000 10000 .6 0.025 0.25 0.5 o_025.json w=4
