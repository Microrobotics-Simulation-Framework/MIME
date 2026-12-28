rest0	python -W ignore bench.py 1 hb=.5,lev=3,rcap=.5/hb=.5,lev=3,rcap=.5,nt=6/hb=.5,lev=3,rcap=.5,nt=6,fan=8/hb=.5,lev=3,rcap=.25/hb=.5,lev=3,rcap=.5,sub=.25/hb=.5,lev=3,rcap=.25,nt=8,fan=12,sub=.25/hb=.5,lev=3,rcap=.5,nroom=8,fan=8/hb=.5,lev=3,rcap=.5,nd=6,nt=6,fan=6 rig_free soft_free sheet_p2 sheet_p05 soft_1e4 bent_p2 > rest0.jsonl
rest1	python -W ignore bench.py 1 hb=.5,lev=3,rcap=.5/hb=.5,lev=3,rcap=.5,nt=6/hb=.5,lev=3,rcap=.5,nt=6,fan=8/hb=.5,lev=3,rcap=.25/hb=.5,lev=3,rcap=.5,sub=.25/hb=.5,lev=3,rcap=.25,nt=8,fan=12,sub=.25/hb=.5,lev=3,rcap=.5,nroom=8,fan=8/hb=.5,lev=3,rcap=.5,nd=6,nt=6,fan=6 two_0.3 two_0.1 two_0.03 two_0.01 > rest1.jsonl
rest2	python -W ignore bench.py 1 hb=.5,lev=3,rcap=.5/hb=.5,lev=3,rcap=.5,nt=6/hb=.5,lev=3,rcap=.5,nt=6,fan=8/hb=.5,lev=3,rcap=.25/hb=.5,lev=3,rcap=.5,sub=.25/hb=.5,lev=3,rcap=.25,nt=8,fan=12,sub=.25/hb=.5,lev=3,rcap=.5,nroom=8,fan=8/hb=.5,lev=3,rcap=.5,nd=6,nt=6,fan=6 two_0.001 tworig_0.1 tworig_0.01 tilt_p02 > rest2.jsonl
flap2_2_r7	python -W ignore mar.py flap2_2_r7.json flap2 2 ref:.7 'n=24'
flap2_2_r5	python -W ignore mar.py flap2_2_r5.json flap2 2 ref:.5 'n=24'
flap2_2_L2	python -W ignore mar.py flap2_2_L2.json flap2 2 cl:1 'hb=.5;lev=3;rcap=.5'
flap2_2_x2	python -W ignore mar.py flap2_2_x2.json flap2 2 cl:1 'hb=.5;lev=3;rcap=.5;carry=0'
flap2_100_r7	python -W ignore mar.py flap2_100_r7.json flap2 100 ref:.7 'n=24'
flap2_100_r5	python -W ignore mar.py flap2_100_r5.json flap2 100 ref:.5 'n=24'
flap2_100_L2	python -W ignore mar.py flap2_100_L2.json flap2 100 cl:1 'hb=.5;lev=3;rcap=.5'
flap2_100_x2	python -W ignore mar.py flap2_100_x2.json flap2 100 cl:1 'hb=.5;lev=3;rcap=.5;carry=0'
flap2_1000_r7	python -W ignore mar.py flap2_1000_r7.json flap2 1000 ref:.7 'n=24'
flap2_1000_r5	python -W ignore mar.py flap2_1000_r5.json flap2 1000 ref:.5 'n=24'
flap2_1000_L2	python -W ignore mar.py flap2_1000_L2.json flap2 1000 cl:1 'hb=.5;lev=3;rcap=.5'
flap2_1000_x2	python -W ignore mar.py flap2_1000_x2.json flap2 1000 cl:1 'hb=.5;lev=3;rcap=.5;carry=0'
hole_rigid	python -W ignore hole.py hole_rigid.json rigid 1 'hb=.5;lev=3;rcap=.5'
hole_soft	python -W ignore hole.py hole_soft.json soft 1 'hb=.5;lev=3;rcap=.5'
