r11ja-13-a	mkdir -p out ; timeout 3000 python own.py try.json tG HARD dt=.00625 out=own_tG_HARD_a ; timeout 3000 python own.py try.json tG HARD dt=.003125 out=own_tG_HARD_b
r11ja-13-b	mkdir -p out ; timeout 3000 python own.py try.json tS HARD dt=.00625 out=own_tS_HARD_a ; timeout 3000 python own.py try.json tS HARD dt=.003125 out=own_tS_HARD_b
r11ja-13-c	mkdir -p out ; timeout 3000 python own.py try.json tT HARD dt=.00625 out=own_tT_HARD_a ; timeout 3000 python own.py try.json tT HARD dt=.003125 out=own_tT_HARD_b
r11ja-13-d	mkdir -p out ; timeout 3000 python own.py try.json tR HARD dt=.00625 out=own_tR_HARD_a ; timeout 3000 python own.py try.json tR HARD dt=.003125 out=own_tR_HARD_b
r11ja-13-e	mkdir -p out ; timeout 3000 python own.py try.json tG FLAGSHIP dt=.00625 out=own_tG_FLAGSHIP_a ; timeout 3000 python own.py try.json tG FLAGSHIP dt=.003125 out=own_tG_FLAGSHIP_b
