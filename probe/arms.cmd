r11wn2-3b	python batch12.py "stop-in HARD .05 who=rad; stop-in HARD .025 who=rad; stop-on HARD .05 who=rad; stop-on HARD .025 who=rad; go-in HARD .05 who=rad; go-in HARD .025 who=rad; go-on HARD .05 who=rad; go-on HARD .025 who=rad"
r11wn2-3d	python batch12.py "meet-off FLAGSHIP .025 who=rad"
r11wn2-3e	python batch12.py "meet-off HARD .05 who=rad"
r11wn2-3g	python batch12.py "pushed_HARD HARD .05 who=rad; pushed_HARD HARD .025 who=rad"
r11wn2-3i	python batch12.py "glide_soft_G10000_FLAGSHIP FLAGSHIP .025 who=rad"
r11wn2-3j	python batch12.py "glide_soft_G10000_HARD HARD .05 who=rad"
r11wn2-3k	python spin12.py 0 1 0.1 3 0.05 .25 1 ring_0_05.json ; python spin12.py 0 1 0.1 3 0.025 .25 1 ring_0_025.json ; python spin12.py 1 1 0.1 6 0.05 .25 1 ring_1_05.json ; python spin12.py 1 1 0.1 6 0.025 .25 1 ring_1_025.json
r11wn2-3l	python spin12.py 0 100 1 0.8 0.05 .25 1 ring_f0_05.json ; python spin12.py 0 100 1 0.8 0.025 .25 1 ring_f0_025.json ; python spin12.py 0 1000 1 0.25 0.05 .25 1 ring_h0_05.json ; python spin12.py 0 1000 1 0.25 0.025 .25 1 ring_h0_025.json
