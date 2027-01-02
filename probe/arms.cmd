r11sft-2-a	python sft.py pushed_HARD .025 out/pushH_.025.json
r11sft-2-b	python sft.py pushed_HARD .05 out/pushH_inn2.json inn=2 next=1e-4
r11sft-2-c	python sft.py pushed_HARD .05 out/pushH_coat2.json coat=2 next=1e-4
r11sft-2-d	python sft.py pushed_HARD .05 out/pushH_room.5.json room=.5 next=1e-4
r11sft-2-e	python sft.py pushed_HARD .05 out/pushH_stiff5.json Gx=1.05 ; python sft.py pushed_HARD .05 out/pushH_next4.json next=1e-4
r11sft-2-f	python sft.py pushed_FLAGSHIP .05 out/pushF_.05.json
r11sft-2-g	python sft.py glide_soft_G10000_FLAGSHIP .05 out/glideF_.05.json
r11sft-2-h	python sft.py glide_soft_G10000_FLAGSHIP .025 out/glideF_.025.json
r11sft-2-i	python sft.py layer .025 out/layH_.025.json point=HARD
r11sft-2-j	python sft.py layer .05 out/layF_.05.json ; python sft.py layer .025 out/layF_.025.json
