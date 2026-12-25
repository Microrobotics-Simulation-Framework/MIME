a0	mkdir -p out && python d3.py k00 --gonly --limit 80; python d3.py g07 --gonly --limit 80
u0	mkdir -p out && python upx.py out k00+g07 mc=60000
a1	mkdir -p out && python d3.py k01 --gonly --limit 80; python d3.py g08 --gonly --limit 80
u1	mkdir -p out && python upx.py out k01+g08 mc=60000
a2	mkdir -p out && python d3.py k02 --gonly --limit 80; python d3.py g09 --gonly --limit 80
u2	mkdir -p out && python upx.py out k02+g09 mc=60000
a3	mkdir -p out && python d3.py g00 --gonly --limit 80; python d3.py g10 --gonly --limit 80
u3	mkdir -p out && python upx.py out g00+g10 mc=60000
a4	mkdir -p out && python d3.py g01 --gonly --limit 80; python d3.py g11 --gonly --limit 80
u4	mkdir -p out && python upx.py out g01+g11 mc=60000
a5	mkdir -p out && python d3.py g02 --gonly --limit 80; python d3.py g12 --gonly --limit 80
u5	mkdir -p out && python upx.py out g02+g12 mc=60000
a6	mkdir -p out && python d3.py g03 --gonly --limit 80; python d3.py g13 --gonly --limit 80
u6	mkdir -p out && python upx.py out g03+g13 mc=60000
a7	mkdir -p out && python d3.py g04 --gonly --limit 80; python d3.py g14 --gonly --limit 80
u7	mkdir -p out && python upx.py out g04+g14 mc=60000
a8	mkdir -p out && python d3.py g05 --gonly --limit 80; python d3.py g15 --gonly --limit 80
u8	mkdir -p out && python upx.py out g05+g15 mc=60000
a9	mkdir -p out && python d3.py g06 --gonly --limit 80
u9	mkdir -p out && python upx.py out g06 mc=60000
b0	mkdir -p out && python runbi.py k00 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g01 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g05 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g09 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g13 6:2/3:1 7:2/3:1 8:2/3:1
b1	mkdir -p out && python runbi.py k01 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g02 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g06 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g10 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g14 6:2/3:1 7:2/3:1 8:2/3:1
b2	mkdir -p out && python runbi.py k02 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g03 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g07 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g11 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g15 6:2/3:1 7:2/3:1 8:2/3:1
b3	mkdir -p out && python runbi.py g00 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g04 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g08 6:2/3:1 7:2/3:1 8:2/3:1; python runbi.py g12 6:2/3:1 7:2/3:1 8:2/3:1
hs01x005	mkdir -p out && python upx.py out s01 shrink=.005 tag=_h05
hs01x02	mkdir -p out && python upx.py out s01 shrink=.02 tag=_h2
hs01x05	mkdir -p out && python upx.py out s01 shrink=.05 tag=_h5
