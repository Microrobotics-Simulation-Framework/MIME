u	mkdir -p out && python upx.py out s02 mc=100000 && python upx.py out r01 mc=100000
a	mkdir -p out && python d3.py s02 --fast --limit 80 && python d3.py r01 --fast --limit 80
b	mkdir -p out && python runbi.py s02 4:2/3:1 5:2/3:1 6:2/3:1 && python runbi.py r01 6:2/3:1 7:2/3:1 8:2/3:1
