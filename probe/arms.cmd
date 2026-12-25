b1	python -W ignore run.py out/b1.json mix F 0.1 3,3,2 Q80:0:0 Qi:0:0 X20:0:0
b01	python -W ignore run.py out/b01.json mix F 0.01 3,3,2 Q80:0:0 Qi:0:0 X20:0:0
c1	python -W ignore run.py out/c1.json mix F 0.1 3,3,2 LX:0:0
c01	python -W ignore run.py out/c01.json mix F 0.01 3,3,2 LX:0:0
d1	python -W ignore run.py out/d1.json mix F 0.1 3,3,2 Q80:1:3 Q50:2:4
d01	python -W ignore run.py out/d01.json mix F 0.01 3,3,2 Q80:1:3 Q50:2:4
p	python -W ignore price.py out/price3.json
