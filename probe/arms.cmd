r11sft-14-a	timeout 2400 python sft.py pushed_HARD .05 out/pushH_.05_fin.json
r11sft-14-b	timeout 2400 python sft.py glide_soft_G10000_HARD .05 out/glideH_.05_fin.json
r11sft-14-c	timeout 2400 python sft.py pushed_HARD .05 out/pushH_.05_fin_l7.json level=.7 next=1e-4 far=1e-4
r11sft-14-d	timeout 2400 python sft.py pushed_HARD .025 out/pushH_.025_fin_l7.json level=.7 next=1e-4 far=1e-4 T=.7
r11sft-14-e	timeout 2400 python sft.py glide_soft_G10000_HARD .025 out/glideH_.025_fin.json
