flap_2_r7	python -W ignore mar.py flap_2_r7.json flap 2 ref:.7 'n=24'
flap_2_r5	python -W ignore mar.py flap_2_r5.json flap 2 ref:.5 'n=24'
flap_2_c2	python -W ignore mar.py flap_2_c2.json flap 2 cl:1 'hb=.5'
flap_2_c3	python -W ignore mar.py flap_2_c3.json flap 2 cl:1 'hb=.35'
flap_2_x2	python -W ignore mar.py flap_2_x2.json flap 2 cl:1 'hb=.5;carry=0'
flap_100_r7	python -W ignore mar.py flap_100_r7.json flap 100 ref:.7 'n=24'
flap_100_r5	python -W ignore mar.py flap_100_r5.json flap 100 ref:.5 'n=24'
flap_100_c2	python -W ignore mar.py flap_100_c2.json flap 100 cl:1 'hb=.5'
flap_100_c3	python -W ignore mar.py flap_100_c3.json flap 100 cl:1 'hb=.35'
flap_100_x2	python -W ignore mar.py flap_100_x2.json flap 100 cl:1 'hb=.5;carry=0'
flap_1000_r7	python -W ignore mar.py flap_1000_r7.json flap 1000 ref:.7 'n=24'
flap_1000_r5	python -W ignore mar.py flap_1000_r5.json flap 1000 ref:.5 'n=24'
flap_1000_c2	python -W ignore mar.py flap_1000_c2.json flap 1000 cl:1 'hb=.5'
flap_1000_c3	python -W ignore mar.py flap_1000_c3.json flap 1000 cl:1 'hb=.35'
flap_1000_x2	python -W ignore mar.py flap_1000_x2.json flap 1000 cl:1 'hb=.5;carry=0'
uni0	python -W ignore uni.py uni0.jsonl rig_free soft_free sheet_p2
uni1	python -W ignore uni.py uni1.jsonl sheet_p05 soft_1e4 bent_p2
uni2	python -W ignore uni.py uni2.jsonl two_0.1 two_0.01
uni3	python -W ignore uni.py uni3.jsonl two_0.001 tworig_0.1
uni4	python -W ignore uni.py uni4.jsonl tworig_0.01 tilt_p02
